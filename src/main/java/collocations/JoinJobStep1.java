package collocations;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.FileStatus;
import org.apache.hadoop.fs.FileSystem;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.LongWritable;
import org.apache.hadoop.io.Text;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.MultipleInputs;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;
import org.apache.hadoop.mapreduce.lib.output.MultipleOutputs;
import org.apache.hadoop.mapreduce.lib.output.TextOutputFormat;

import java.io.BufferedReader;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStreamReader;

public class JoinJobStep1 {

    // ============================================================
    // MAPPER
    // ============================================================
    public static class Step1Mapper extends Mapper<LongWritable, Text, Text, Text> {

        private final Text outKey = new Text();
        private final Text outVal = new Text();

        @Override
        public void map(LongWritable key, Text value, Context ctx)
                throws IOException, InterruptedException {

            // Format: decade \t token \t count
            String[] parts = value.toString().split("\t");
            if (parts.length < 3) return;

            String decade = parts[0];
            String token  = parts[1];
            String count  = parts[2];

            // BIGRAM case
            if (token.contains(" ")) {
                String[] w = token.split(" ");
                if (w.length == 2) {
                    String w1 = w[0];
                    String w2 = w[1];

                    outKey.set(decade + "\t" + w1);
                    // Sort prefix "1" → BIGRAM records come AFTER unigrams
                    outVal.set("1\t" + w2 + "\t" + count);
                    ctx.write(outKey, outVal);
                    return;
                }
            }

            // UNIGRAM case
            outKey.set(decade + "\t" + token);
            // Sort prefix "0" → UNIGRAM always appears first
            outVal.set("0\t" + count);
            ctx.write(outKey, outVal);
        }
    }


    // ============================================================
    // REDUCER — STREAMING, NO LISTS
    // ============================================================
    public static class Step1Reducer extends Reducer<Text, Text, Text, Text> {

        private MultipleOutputs<Text, Text> mos;
        private long N;

        @Override
        protected void setup(Context context) throws IOException, InterruptedException {
            mos = new MultipleOutputs<>(context);
            Configuration conf = context.getConfiguration();
            N = conf.getLong("collocations.N", 0);

            // Write stats ONCE
            mos.write("stats", new Text("N*"), new Text(Long.toString(N)));
        }

        private final Text outKey = new Text();
        private final Text outVal = new Text();

        @Override
        public void reduce(Text key, Iterable<Text> values, Context ctx)
                throws IOException, InterruptedException {

            String[] dk = key.toString().split("\t");
            if (dk.length < 2) return;

            String decade = dk[0];
            String w1     = dk[1];

            int c1 = 0;
            boolean first = true;

            // Because of "0\t..." < "1\t...",
            // Hadoop guarantees the U-record comes FIRST.
            for (Text v : values) {
                String[] p = v.toString().split("\t");

                if (first) {
                    // First value MUST be unigram: "0   c1"
                    if (!p[0].equals("0")) {
                        // If no unigram exists—skip
                        return;
                    }
                    try { c1 = Integer.parseInt(p[1]); } catch (Exception ignored) {}
                    first = false;
                    continue;
                }

                // Remaining values: "1   w2   c12"
                if (p.length >= 3) {
                    String w2  = p[1];
                    String c12 = p[2];

                    outKey.set(decade + "\t" + w1 + " " + w2);
                    outVal.set(c12 + "\t" + c1);
                    ctx.write(outKey, outVal);
                }
            }
        }
        @Override
        protected void cleanup(Context context) throws IOException, InterruptedException {
            mos.close();
        }
    }


    // ============================================================
    // DRIVER
    // ============================================================
    public static void main(String[] args) throws Exception {

        if (args.length != 3) {
            System.err.println("Usage: JoinJobStep1 <bigrams> <unigrams> <output>");
            System.exit(1);
        }

        String bigramInput = args[0];
        String unigramInput = args[1];
        String output = args[2];

        Configuration conf = new Configuration();

        
        // 1. Locate the stats file produced in Step1
        Path statsFile1 = findStatsFile(new Path(bigramInput), conf);
        Path statsFile2 = findStatsFile(new Path(unigramInput), conf);

        // 2. Read N
        long N = readNFromStats(statsFile1, conf) + readNFromStats(statsFile2, conf);
        System.out.println("Loaded N = " + N);

        // 3. Put N into the configuration
        conf.setLong("collocations.N", N);

        Job job = Job.getInstance(conf, "JoinJobStep1");
        job.setJarByClass(JoinJobStep1.class);

        MultipleOutputs.addNamedOutput(
            job,
            "stats",
            TextOutputFormat.class,
            Text.class,
            Text.class
        );
        
        conf.setLong("collocations.N", N);


        MultipleInputs.addInputPath(job, new Path(bigramInput),
                TextInputFormat.class, Step1Mapper.class);
        MultipleInputs.addInputPath(job, new Path(unigramInput),
                TextInputFormat.class, Step1Mapper.class);

        job.setReducerClass(Step1Reducer.class);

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

/*
java -cp target/collocations-1.0-SNAPSHOT.jar collocations.Main target/collocations-1.0-SNAPSHOT.jar my-test-bucket-lior eng s3://my-test-bucket-lior/test-output lior-key
 */