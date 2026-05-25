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
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;


public class Step2 {

    public static double computeLLR(
            int c12,
            int c1,
            int c2,
            Long N
    ) {
        if (c12 <= 0 || c1 <= 0 || c2 <= 0 || N <= 0) {
            return 0.0;
        }

        // Expected counts
        double p = (double) c2 / N;

        double E12 = c1 * p;
        double E1_ = c1 * (1 - p);
        double E_2 = (N - c1) * p;
        double E__ = (N - c1) * (1 - p);

        // Observed counts
        double k12 = c12;
        double k1_ = c1 - c12;
        double k_2 = c2 - c12;
        double k__ = N - c1 - c2 + c12;

        // LLR = 2 * Σ k log(k/E)
        double llr = 0.0;
        llr += xlogx(k12, E12);
        llr += xlogx(k1_, E1_);
        llr += xlogx(k_2, E_2);
        llr += xlogx(k__, E__);
        llr *= 2.0;

        return llr;
    }

    // Helper function
    private static double xlogx(double k, double E) {
        if (k <= 0 || E <= 0) return 0.0;
        return k * Math.log(k / E);
    }

    // -------------------------
    // Mapper
    // -------------------------
    public static class step2Mapper
            extends Mapper<LongWritable, Text, Text, Text> {

        private final Text outKey = new Text();
        private final Text outVal = new Text();
        private Set<String> stopwords;

        @Override
        protected void setup(Context context) throws IOException {
            Configuration conf = context.getConfiguration();
            String lang = conf.get("collocations.language", "eng").toLowerCase();

            String stopFile = lang.equals("heb")
                    ? "heb-stopwords.txt"
                    : "eng-stopwords.txt";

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

            String[] parts = line.split("\t");

            if (parts.length < 3) return;

            String ngram = parts[1].toLowerCase();       // "new york"
            String decade = parts[0];


            String[] tokens = ngram.split(" ");

            if (tokens.length == 2){  // ensure it's a bigram

                String c12 = parts[2];
                String c1 = parts[3];

                String w1 = tokens[0];
                String w2 = tokens[1];

                String bigramKey = decade + "\t" + w2;
                String bigramVal = w1 + "\t" + c12 + "\t" + c1;

                outKey.set(bigramKey);
                outVal.set(bigramVal);

                context.write(outKey, outVal);
            }
            else if(tokens.length == 1){
                String c1 = parts[2];
                String w = tokens[0];

                String bigramKey = decade + "\t" + w;
                String bigramVal = ""+c1;

                outKey.set(bigramKey);
                outVal.set(bigramVal);

                context.write(outKey, outVal);
            }
        }
    }

    // -------------------------
    // Reducer
    // -------------------------

    public static class step2Reducer
            extends Reducer<Text, Text, Text, Text> {

        private final Text outKey = new Text();
        private final Text outVal = new Text();

        @Override
        protected void reduce(Text key, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            // Key format: "decade\tw2"
            String[] keyParts = key.toString().split("\t");
            String decade = keyParts[0];
            String w2 = keyParts[1];

            int c2 = 0; // Unigram count for w2

            // Store all Step1 records (could be multiple)
            List<String[]> buffer = new ArrayList<>();

            for (Text v : values) {
                String val = v.toString();
                String[] parts = val.split("\t");

                if (parts.length == 1) {
                    // unigram record
                    c2 = Integer.parseInt(parts[0]);
                } else {
                    // Step1 record: w1, c12, c1
                    buffer.add(parts);
                }
            }

            // Now we can join every w1 with c2
            for (String[] rec : buffer) {

                String w1 = rec[0];
                int c12 = Integer.parseInt(rec[1]);
                int c1  = Integer.parseInt(rec[2]);
                Long N = context.getConfiguration().getLong("collocations.N", -1);
                double llr = computeLLR(c12,c1,c2,N);


                outKey.set(decade + "\t" + w1 + " " + w2);
                outVal.set("llr: "+ llr + "\tc12: " + c12 + "\tc1: " + c1 + "\tc2: " + c2 +"\tN: "+N);

                context.write(outKey, outVal);
            }
        }
    }

    // -------------------------
    // Driver
    // -------------------------
    public static void main(String[] args) throws Exception {

        String input = args[0];
        String output = args[1];

        Configuration conf = new Configuration();

        
        // 1. Locate the stats file produced in Step1
        Path statsFile = findStatsFile(new Path(input), conf);

        // 2. Read N
        long N = readNFromStats(statsFile, conf);
        System.out.println("Loaded N = " + N);

        // 3. Put N into the configuration
        conf.setLong("collocations.N", N);

        Job job = Job.getInstance(conf, "BigramCountPerDecade-" + "eng");
        job.setJarByClass(Step2.class);

        job.setMapperClass(step2Mapper.class);
        job.setReducerClass(step2Reducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);
        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        job.setInputFormatClass(TextInputFormat.class);

        FileInputFormat.addInputPath(job, new Path(input)); // step1
        FileOutputFormat.setOutputPath(job, new Path(output));

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }

    private static long readNFromStats(Path statsPath, Configuration conf) throws IOException {
        FileSystem fs = statsPath.getFileSystem(conf);
        long N = 0;

        try (BufferedReader br = new BufferedReader(new InputStreamReader(fs.open(statsPath)))) {
            String line = br.readLine();   // first (and only) line
            if (line == null) return 0;

            String[] parts = line.split("\t");
            if (parts.length == 2) {
                N = Long.parseLong(parts[1]);
            } else {
                // maybe format is: "N*\t123456"
                N = Long.parseLong(parts[parts.length - 1]);
            }
        }

        return N;
    }
    private static Path findStatsFile(Path dir, Configuration conf) throws IOException {
        FileSystem fs = dir.getFileSystem(conf);
        for (FileStatus status : fs.listStatus(dir)) {
            String name = status.getPath().getName();
            if (name.startsWith("stats-")) {
                return status.getPath();
            }
        }
        throw new FileNotFoundException("No stats file found under " + dir);
    }
}
