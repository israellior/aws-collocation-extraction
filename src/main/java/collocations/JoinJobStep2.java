package collocations;

import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStreamReader;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.MultipleInputs;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;

public class JoinJobStep2 {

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

    // ===============================================================
    // MAPPER
    // ===============================================================
    public static class Step2Mapper extends Mapper<LongWritable, Text, Text, Text> {

        private final Text outKey = new Text();
        private final Text outVal = new Text();

        @Override
        public void map(LongWritable key, Text value, Context ctx)
                throws IOException, InterruptedException {

            String line = value.toString().trim();
            if (line.isEmpty()) return;

            String[] parts = line.split("\t");

            // ----------------------------------------------------------
            // CASE 1: Output from Step1
            // Format: decade   w1_w2   c12   c1
            // ----------------------------------------------------------
            if (parts.length >= 4 && parts[1].contains(" ")) {

                String decade = parts[0];
                String w1_w2  = parts[1];
                String c12    = parts[2];
                String c1     = parts[3];

                String[] ws = w1_w2.split(" ");
                if (ws.length != 2) return;

                String w1 = ws[0];
                String w2 = ws[1];

                // Key = (decade, w2)
                outKey.set(decade + "\t" + w2);

                // Prefix "1" means: BIGRAM-PARTIAL record (should sort after unigram)
                outVal.set("1\t" + w1 + "\t" + c12 + "\t" + c1);
                ctx.write(outKey, outVal);
                return;
            }

            // ----------------------------------------------------------
            // CASE 2: UNIGRAM (w2, c2)
            // Format: decade   w2   c2
            // ----------------------------------------------------------
            if (parts.length >= 3) {
                String decade = parts[0];
                String w2     = parts[1];
                String c2     = parts[2];

                outKey.set(decade + "\t" + w2);

                // Prefix "0" ensures this arrives BEFORE all "1" records
                outVal.set("0\t" + c2);
                ctx.write(outKey, outVal);
            }
        }
    }


    // ===============================================================
    // REDUCER  —  ZERO LOCAL AGGREGATION
    // ===============================================================
    public static class Step2Reducer extends Reducer<Text, Text, Text, Text> {

        private final Text outKey = new Text();
        private final Text outVal = new Text();

        @Override
        public void reduce(Text key, Iterable<Text> values, Context ctx)
                throws IOException, InterruptedException {

            // Key = decade \t w2
            String[] kp = key.toString().split("\t");
            if (kp.length < 2) return;

            String decade = kp[0];
            String w2     = kp[1];

            int c2 = 0;
            boolean first = true;

            for (Text v : values) {

                String[] p = v.toString().split("\t");

                // First record MUST be unigram "0\t<c2>"
                if (first) {
                    if (!p[0].equals("0")) {
                        // Cannot join without unigram count
                        return;
                    }
                    try { c2 = Integer.parseInt(p[1]); } catch (Exception ignored) {}
                    first = false;
                    continue;
                }

                // B record: "1   w1   c12   c1"
                if (p.length >= 4) {
                    String w1  = p[1];
                    
                    int c12 = Integer.parseInt(p[2]);
                    int c1  = Integer.parseInt(p[3]);
                    Long N = ctx.getConfiguration().getLong("collocations.N", -1);;
                    double llr = computeLLR(c12,c1,c2,N);

                    outKey.set(decade + "\t" + w1 + " " + w2);
                    outVal.set("llr: "+ llr + "\tc12: " + c12 + "\tc1: " + c1 + "\tc2: " + c2 +"\tN: "+N);
                    ctx.write(outKey, outVal);
                }
            }
        }
    }


    // ===============================================================
    // DRIVER
    // ===============================================================
    public static void main(String[] args) throws Exception {

        if (args.length != 3) {
            System.err.println("Usage: JoinJobStep2 <step1out> <unigrams> <output>");
            System.exit(1);
        }

        String step1Output = args[0];
        String unigramInput = args[1];
        String output = args[2];

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "JoinJobStep2");
        job.setJarByClass(JoinJobStep2.class);

        
        // 1. Locate the stats file produced in Step1
        Path statsFile = findStatsFile(new Path(step1Output), conf);

        // 2. Read N
        long N = readNFromStats(statsFile, conf);
        System.out.println("Loaded N = " + N);

        // 3. Put N into the configuration
        job.getConfiguration().setLong("collocations.N", N);

        MultipleInputs.addInputPath(job, new Path(step1Output),
                TextInputFormat.class, Step2Mapper.class);

        MultipleInputs.addInputPath(job, new Path(unigramInput),
                TextInputFormat.class, Step2Mapper.class);

        job.setReducerClass(Step2Reducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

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