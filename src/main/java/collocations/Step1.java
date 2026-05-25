package collocations;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
//import org.apache.hadoop.mapred.TextOutputFormat;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.util.hash.MurmurHash;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;


import com.google.re2j.Pattern;

import org.apache.hadoop.mapreduce.lib.input.SequenceFileInputFormat;


public class Step1 {

    // -------------------------
    // Helper: year → decade
    // -------------------------
    private static int toDecade(int year) {
        return (year / 10) * 10;   
    }

    // -------------------------
    // Hash code
    // -------------------------
    private static int hashToRange(String s) {
        byte[] bytes = s.getBytes(StandardCharsets.UTF_8);

        // int hash = MurmurHash.getInstance().hash(bytes, bytes.length, 0);
        int h = MurmurHash.getInstance().hash(bytes, bytes.length, 0);

        h &= 0x7fffffff; // make positive
        return h % 5;
    }

    // -------------------------
    // Mapper
    // -------------------------
public static class step1Mapper extends Mapper<LongWritable, Text, Text, Text> {

    private final Text outKey = new Text();
    private final Text outVal = new Text();
    private Set<String> stopwords;
    private Pattern validWordPattern;

    @Override
    protected void setup(Context context) throws IOException {

        Configuration conf = context.getConfiguration();
        String lang = conf.get("collocations.language", "eng").toLowerCase();

        // Select stopword file
        String stopFile = lang.equals("heb") ? "heb-stopwords.txt" : "eng-stopwords.txt";

        // Select regex
        if (lang.equals("heb")) {
            validWordPattern = Pattern.compile("^[\\p{Hebrew}]+([-'][\\p{Hebrew}]+)*$");
        } else {
            validWordPattern = Pattern.compile("^[a-zA-Z]+([-'][a-zA-Z]+)*$");
        }

        stopwords = new HashSet<>();

        InputStream is = getClass().getClassLoader().getResourceAsStream(stopFile);
        if (is == null) throw new FileNotFoundException("Stopword file not found: " + stopFile);

        try (BufferedReader br = new BufferedReader(new InputStreamReader(is, "UTF-8"))) {
            String line;
            while ((line = br.readLine()) != null) {
                line = line.trim().toLowerCase();
                if (!line.isEmpty() && !line.startsWith("#")) {
                    stopwords.add(line);
                }
            }
        }

        System.out.println("[INFO] Loaded stopwords: " + stopwords.size() + " (" + lang + ")");
    }

        @Override
        protected void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String line = value.toString().trim();
            if (line.isEmpty()) return;

            // Format: "w1 w2<TAB>year<TAB>match_count<TAB>volume_count"
            String[] parts = line.split("\t");
            if (parts.length < 3) return;

            String ngram = parts[0].toLowerCase();       // "new york"
            String yearStr = parts[1];
            String countStr = parts[2];

            String[] tokens = ngram.split(" ");

            int year, count;
                try {
                    year = Integer.parseInt(yearStr);
                    count = Integer.parseInt(countStr);
                } catch (NumberFormatException e) {
                    return;
                }
            int decade = toDecade(year);
//===============================================
                outKey.set("N*\tN*");
                outVal.set(countStr);
                context.write(outKey, outVal);
//================================================  
            if (tokens.length == 2){  // ensure it's a bigram

                String w1 = tokens[0];
                String w2 = tokens[1];

                // stopword filtering
                if (stopwords.contains(w1) || stopwords.contains(w2)) return;
                // skip bad word
                if (!validWordPattern.matcher(w1).matches() || !validWordPattern.matcher(w2).matches()) return; 
                
                String bigramKey = decade + "\t" + w1 + "\t" + hashToRange(w1 + " " + w2);
                String bigramVal = w2 + "\t" + count;

                outKey.set(bigramKey);
                outVal.set(bigramVal);

                context.write(outKey, outVal);
            }
            else if(tokens.length == 1){

                String w = tokens[0];

                // stopword filtering
                if (stopwords.contains(w)) return;
                // skip bad word
                if (!validWordPattern.matcher(w).matches()) return; 


                String unigramKey = decade + "\t" + w;
                String unigramVal = ""+count;
                
                for(int i=0 ; i<5 ; i++){
                    outKey.set(unigramKey + "\t" + i);
                    outVal.set(unigramVal);
                    context.write(outKey, outVal);
                }

            }
        }
    }

    // -------------------------
    // Reducer
    // -------------------------
    public static class step1Reducer
            extends Reducer<Text, Text, Text, Text> {

        private MultipleOutputs<Text, Text> mos;

        @Override
        protected void setup(Context context) {
            mos = new MultipleOutputs<>(context);
        }

        private final Text outVal = new Text();
        private final Text outKey = new Text();

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            String[] keyParts = key.toString().split("\t");
            String decade = keyParts[0];
            String w1 = keyParts[1];

            int sumC1 = 0;

            Map<String, Integer> map = new HashMap<>();

            for (Text v : values) {

                String val = v.toString();
                String[] parts = val.split("\t");

                if(parts.length == 1){
                    sumC1 += Integer.parseInt(parts[0]);
                }

                else if(parts.length == 2){

                    String w2 = parts[0];
                    int C12 = Integer.parseInt(parts[1]);

                    if(map.containsKey(w2))
                        map.put(w2, map.get(w2) + C12);
                    else
                        map.put(w2,C12);
                }
            }
            if(decade.equals("N*")){
                mos.write("stats",
                  new Text("N*"),
                  new Text("" + sumC1));
                  return;
            }
                outKey.set(decade + "\t" + w1 );
                outVal.set(sumC1+"");
                context.write(outKey, outVal);

            for (Map.Entry<String, Integer> entry : map.entrySet()) {
                String w2 = entry.getKey();
                int c12 = entry.getValue();
                outKey.set(decade + "\t" + w1 + " " + w2);
                outVal.set(c12 + "\t" + sumC1);
                context.write(outKey, outVal);
            
            }
        }
        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            mos.close();
        }
    }

    public static class step1Combiner
        extends Reducer<Text, Text, Text, Text> {

        private final Text outVal = new Text();

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            int sumC1 = 0;
            Map<String, Integer> partial = new HashMap<>();

            for (Text v : values) {
                String[] parts = v.toString().split("\t");

                if (parts.length == 1) {
                    // unigram count
                    sumC1 += Integer.parseInt(parts[0]);
                } else {
                    // bigram partial count
                    String w2 = parts[0];
                    int c12 = Integer.parseInt(parts[1]);

                    partial.merge(w2, c12, Integer::sum);
                }
            }

            // Emit partial unigram
            if (sumC1 > 0) {
                outVal.set(Integer.toString(sumC1));
                context.write(key, outVal);
            }

            // Emit partial bigrams
            for (Map.Entry<String, Integer> e : partial.entrySet()) {
                outVal.set(e.getKey() + "\t" + e.getValue());
                context.write(key, outVal);
            }
        }
    }

    // -------------------------
    // Driver
    // -------------------------
    public static void main(String[] args) throws Exception {

        String input1 = args[0];
        String input2 = args[1];
        String output = args[2];
        String lang = args[3].toLowerCase();

        Configuration conf = new Configuration();
        conf.set("collocations.language", lang);

        Job job = Job.getInstance(conf, "BigramCountPerDecade-" + lang);
        job.setJarByClass(Step1.class);

        job.setMapperClass(step1Mapper.class);
        job.setCombinerClass(step1Combiner.class);
        job.setReducerClass(step1Reducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        job.setInputFormatClass(SequenceFileInputFormat.class);

        FileInputFormat.addInputPath(job, new Path(input1));
        FileInputFormat.addInputPath(job, new Path(input2));
        FileOutputFormat.setOutputPath(job, new Path(output));

        MultipleOutputs.addNamedOutput(
            job,
            "stats",
            TextOutputFormat.class,
            Text.class,
            Text.class
        );

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
