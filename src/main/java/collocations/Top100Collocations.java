package collocations;

import java.io.IOException;
import java.util.*;

import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.hadoop.io.*;
import org.apache.hadoop.mapreduce.*;
import org.apache.hadoop.mapreduce.lib.input.FileInputFormat;
import org.apache.hadoop.mapreduce.lib.input.TextInputFormat;
import org.apache.hadoop.mapreduce.lib.output.FileOutputFormat;


public class Top100Collocations {

    // -----------------------------------------
    // Mapper
    // -----------------------------------------
    public static class Top100Mapper
            extends Mapper<LongWritable, Text, Text, Text> {

        private final Text outKey = new Text();
        private final Text outVal = new Text();

        @Override
        protected void map(LongWritable key, Text value, Context context)
                throws IOException, InterruptedException {

            String[] parts = value.toString().split("\t");

            String decade = parts[0];
            String w1_w2 = parts[1];
            String llr = parts[2].toString().split(" ")[1];

            outKey.set(decade);
            outVal.set(w1_w2 + " " + llr);
            context.write(outKey, outVal);
        }
    }

    // -----------------------------------------
    // Reducer
    // -----------------------------------------
    public static class Top100Reducer
            extends Reducer<Text, Text, Text, Text> {

        private static final int TOP_K = 100;

        @Override
        protected void reduce(Text decade, Iterable<Text> values, Context context)
                throws IOException, InterruptedException {

            // Min-heap sorted by LLR (smallest first)
            PriorityQueue<Colloc> heap = new PriorityQueue<>(TOP_K);

            for (Text v : values) {
                String[] parts = v.toString().split("\\s+");
                if (parts.length != 3) continue;

                String w1 = parts[0];
                String w2 = parts[1];
                double llr;

                try {
                    llr = Double.parseDouble(parts[2]);
                } catch (NumberFormatException e) {
                    continue;
                }

                Colloc c = new Colloc(w1, w2, llr);

                if (heap.size() < TOP_K) {
                    heap.offer(c);
                } else if (heap.peek().llr < llr) {
                    heap.poll();
                    heap.offer(c);
                }
            }

            // Convert heap → sorted list (descending)
            List<Colloc> sorted = new ArrayList<>(heap);
            sorted.sort((a, b) -> Double.compare(b.llr, a.llr));

            // Output
            for (Colloc c : sorted) {
                context.write(decade, new Text(c.w1 + "\t" + c.w2 + "\t" + c.llr));
            }
        }

        // Helper class for heap
        static class Colloc implements Comparable<Colloc> {
            String w1, w2;
            double llr;

            Colloc(String w1, String w2, double llr) {
                this.w1 = w1;
                this.w2 = w2;
                this.llr = llr;
            }

            @Override
            public int compareTo(Colloc other) {
                return Double.compare(this.llr, other.llr); // min-heap
            }
        }
    }

    // -----------------------------------------
    // Driver
    // -----------------------------------------
    public static void main(String[] args) throws Exception {

        if (args.length < 2) {
            System.err.println("Usage: Top100Collocations <input> <output>");
            System.exit(1);
        }

        String input = args[0];
        String output = args[1];

        Configuration conf = new Configuration();
        Job job = Job.getInstance(conf, "Top100Collocations");

        job.setJarByClass(Top100Collocations.class);

        job.setMapperClass(Top100Mapper.class);
        job.setReducerClass(Top100Reducer.class);

        job.setMapOutputKeyClass(Text.class);
        job.setMapOutputValueClass(Text.class);

        job.setOutputKeyClass(Text.class);
        job.setOutputValueClass(Text.class);

        job.setInputFormatClass(TextInputFormat.class);

        FileInputFormat.addInputPath(job, new Path(input));
        FileOutputFormat.setOutputPath(job, new Path(output));

        System.exit(job.waitForCompletion(true) ? 0 : 1);
    }
}
