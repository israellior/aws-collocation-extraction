package collocations;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.IntWritable;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.Job;
import org.apache.hadoop.mapreduce.Mapper;
import org.apache.hadoop.mapreduce.Reducer;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.SequenceFileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.util.ToolRunner;

import com.google.re2j.Pattern;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.util.HashSet;
import java.util.Set;


public class UnigramCountPerDecade {

    // ==========================
    //        MAPPER
    // ==========================
    public static class UnigramMapper
        extends Mapper<LongWritable, Text, Text, LongWritable>{

        private final Text outKey = new Text();
        private final LongWritable outVal = new LongWritable();

        private final Set<String> stopwords = new HashSet<>();
        private Pattern validWordPattern;
        private String language;

        @Override
        protected void setup(Context context) throws IOException {

            Configuration conf = context.getConfiguration();
            language = conf.get("collocations.language", "eng").toLowerCase();

            String stopwordsFile = language.equals("heb")
                    ? "heb-stopwords.txt"
                    : "eng-stopwords.txt";

                        // Select regex
            if (language.equals("heb")) {
                validWordPattern = Pattern.compile("^[\\p{Hebrew}]+([-'][\\p{Hebrew}]+)*$");
            } else {
                validWordPattern = Pattern.compile("^[a-zA-Z]+([-'][a-zA-Z]+)*$");
            }

            System.out.println("[INFO] Loading stopwords from resource: " + stopwordsFile);

            InputStream is = getClass().getClassLoader().getResourceAsStream(stopwordsFile);
            if (is == null) {
                System.err.println("[ERROR] Stopwords file not found in resources: " + stopwordsFile);
                return;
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

            System.out.println("[INFO] Loaded " + stopwords.size() + " stopwords.");
        }

        private String getDecade(long year) {
            return Long.toString((year / 10) * 10);  // 1987 → 1980
        }

        @Override
        protected void map(LongWritable key, Text value, Context context)
            throws IOException, InterruptedException {

            String[] parts = value.toString().split("\t");
            if (parts.length < 3) return;

            String token = parts[0].trim().toLowerCase();
            String yearStr = parts[1].trim();
            String countStr = parts[2].trim();

            if (token.isEmpty()) return;

            if (stopwords.contains(token)) return;
            if (!validWordPattern.matcher(token).matches()) return; 

            long year, count;
            try {
                year = Long.parseLong(yearStr);
                count = Long.parseLong(countStr);
            } catch (NumberFormatException e) {
                return;
            }
            outKey.set("N*\tN*");
            outVal.set(count);
            context.write(outKey, outVal);
            
            String decade = getDecade(year);

            outKey.set(decade + "\t" + token);
            outVal.set(count);

            context.write(outKey, outVal);
        }
    }

    // ==========================
    //        REDUCER
    // ==========================
    public static class UnigramReducer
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
            for (LongWritable v : values) sum += v.get();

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

    // ==========================
    //        MAIN (DRIVER)
    // ==========================
    public static void main(String[] args) throws Exception {

        if (args.length < 3) {
            System.err.println("Usage: UnigramCountPerDecade <input> <output> <lang>");
            System.err.println("  lang = eng | heb");
            System.exit(1);
        }

        String input = args[0];
        String output = args[1];
        String lang = args[2];

        Configuration conf = new Configuration();
        conf.set("collocations.language", lang);

        Job job = Job.getInstance(conf, "UnigramCountPerDecade-" + lang);
        job.setJarByClass(UnigramCountPerDecade.class);

        job.setMapperClass(UnigramMapper.class);
        job.setCombinerClass(step1Combiner.class);
        job.setReducerClass(UnigramReducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(LongWritable.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(LongWritable.class);

        // REQUIRED for Google N-grams (SequenceFile + LZO)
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