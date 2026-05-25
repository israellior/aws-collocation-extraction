package collocations;

import java.io.*;
import java.util.*;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;

import com.google.re2j.Pattern;

import org.apache.hadoop.mapreduce.lib.input.SequenceFileInputFormat;

import java.nio.charset.StandardCharsets;
import org.apache.hadoop.util.hash.MurmurHash;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;


public class BigramCountPerDecade {

    // -------------------------
    // Helper: year → decade
    // -------------------------
    private static int toDecade(int year) {
        return (year / 10) * 10;   // 1984 → 1980
    }

    // -------------------------
    // Mapper
    // -------------------------
    public static class BigramMapper
            extends Mapper<LongWritable, Text, Text, LongWritable> {

        private final Text outKey = new Text();
        private final LongWritable outVal = new LongWritable();
        private Set<String> stopwords;
        private Pattern validWordPattern;

        @Override
        protected void setup(Context context) throws IOException {
            Configuration conf = context.getConfiguration();
            String lang = conf.get("collocations.language", "eng").toLowerCase();

            String stopFile = lang.equals("heb")
                    ? "heb-stopwords.txt"
                    : "eng-stopwords.txt";

            // Select regex
            if (lang.equals("heb")) {
                validWordPattern = Pattern.compile("^[\\p{Hebrew}]+([-'][\\p{Hebrew}]+)*$");
            } else {
                validWordPattern = Pattern.compile("^[a-zA-Z]+([-'][a-zA-Z]+)*$");
            }

            stopwords = new HashSet<>();

            InputStream is = getClass().getClassLoader().getResourceAsStream(stopFile);
            if (is == null) {
                throw new FileNotFoundException("Stopword file not found: " + stopFile);
            }

            try (BufferedReader br = new BufferedReader(new InputStreamReader(is, "UTF-8"))) {
                String line;
                while ((line = br.readLine()) != null) {
                    line = line.trim().toLowerCase();
                    if (!line.isEmpty() && !line.startsWith("#")) {
                        stopwords.add(line);
                    }
                }
            }

            System.out.println("[INFO] Loaded stopwords: " + stopwords.size());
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
            if (tokens.length != 2) return;  // ensure it's a bigram

            String w1 = tokens[0];
            String w2 = tokens[1];

            int year, count;
            try {
                year = Integer.parseInt(yearStr);
                count = Integer.parseInt(countStr);
            } catch (NumberFormatException e) {
                return;
            }

            outKey.set("N*\tN*");
            outVal.set(count);
            context.write(outKey, outVal);

            // stopword filtering
            if (stopwords.contains(w1) || stopwords.contains(w2)) return;

            if (!validWordPattern.matcher(w1).matches() || !validWordPattern.matcher(w2).matches()) return; 


            int decade = toDecade(year);
            String bigramKey = decade + "\t" + w1 + " " + w2;

            outKey.set(bigramKey);
            outVal.set(count);

            context.write(outKey, outVal);
        }
    }

    // -------------------------
    // Reducer
    // -------------------------
    public static class BigramReducer
            extends Reducer<Text, LongWritable, Text, LongWritable> {

        private MultipleOutputs<Text, LongWritable> mos;
        @Override
        protected void setup(Context context) {
            mos = new MultipleOutputs<>(context);
        }

        private final LongWritable outVal = new LongWritable();

        @Override
        protected void reduce(Text key, Iterable<LongWritable> values, Context context)
                throws IOException, InterruptedException {

            long sum = 0;
            for (LongWritable v : values) {
                sum += v.get();
            }

            if(key.toString().startsWith("N*")){
                mos.write("stats", new Text("N*"), sum);
                return;
            }
            outVal.set(sum);
            context.write(key, outVal);
        }
        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            mos.close();
        }
    }

    public static class step1Combiner
        extends Reducer<Text, LongWritable, Text, LongWritable> {

        private final LongWritable outVal = new LongWritable();

        @Override
        protected void reduce(Text key, Iterable<LongWritable> values, Context context)
                throws IOException, InterruptedException {

            long sum = 0;
            for (LongWritable v : values) {
                sum += v.get();
            }

            outVal.set(sum);
            context.write(key, outVal);
        }
    }

    // -------------------------
    // Driver
    // -------------------------
    public static void main(String[] args) throws Exception {
        if (args.length < 3) {
            System.err.println("Usage: BigramCountPerDecade <input> <output> <lang>");
            System.err.println("  lang = eng | heb");
            System.exit(1);
        }

        String input = args[0];
        String output = args[1];
        String lang = args[2].toLowerCase();

        String stopFile = lang.equals("heb") ? "heb-stopwords.txt" : "eng-stopwords.txt";

        Configuration conf = new Configuration();
        conf.set("collocations.language", lang);

        //Configuration conf = new Configuration();
        //conf.set("stopwords", stopFile);

        Job job = Job.getInstance(conf, "BigramCountPerDecade-" + lang);
        job.setJarByClass(BigramCountPerDecade.class);

        job.setMapperClass(BigramMapper.class);
        job.setCombinerClass(step1Combiner.class);
        job.setReducerClass(BigramReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(LongWritable.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(LongWritable.class);

        // THE REQUIRED FIX — read Google N-grams sequence files
        job.setInputFormatClass(SequenceFileInputFormat.class);

        FileInputFormat.addInputPath(job, new Path(input));
        FileOutputFormat.setOutputPath(job, new Path(output));

        MultipleOutputs.addNamedOutput(
            job,
            "stats",
            TextOutputFormat.class,
            Text.class,
            LongWritable.class
        );

        System.exit(job.waitForCompletion(true) ? 0 : 1);   
    }
}
