package collocations;

import com.amazonaws.regions.Regions;
import com.amazonaws.services.elasticmapreduce.*;
import com.amazonaws.services.elasticmapreduce.model.*;
import com.amazonaws.services.s3.*;
import com.amazonaws.services.s3.model.*;

import java.io.File;
import java.util.Scanner;

public class Main {

    public static void main(String[] args) throws Exception {

        Scanner scanner = new Scanner(System.in);

        // --------------------------------------------------------
        // Language selection
        // --------------------------------------------------------
        System.out.println("Select language:");
        System.out.println("  1) English (eng)");
        System.out.println("  2) Hebrew  (heb)");
        System.out.print("Enter choice (1 or 2): ");

        String language;
        int langChoice = scanner.nextInt();
        if (langChoice == 1) {
            language = "eng";
        } else if (langChoice == 2) {
            language = "heb";
        } else {
            System.err.println("Invalid choice. Exiting.");
            return;
        }

        // --------------------------------------------------------
        // Workflow selection
        // --------------------------------------------------------
        System.out.println("\nSelect workflow mode:");
        System.out.println("  1) (5-step pipeline)");
        System.out.println("  2) (3-step pipeline)");
        System.out.print("Enter choice (1 or 2): ");

        String mode;
        int modeChoice = scanner.nextInt();
        if (modeChoice == 1) {
            mode = "noagg";
        } else if (modeChoice == 2) {
            mode = "agg";
        } else {
            System.err.println("Invalid choice. Exiting.");
            return;
        }

        System.out.println("\nRunning with: language=" + language + ", mode=" + mode);

        // --------------------------------------------------------
        // Parameters
        // --------------------------------------------------------
        String localJarPath = "target/collocations-1.0-SNAPSHOT.jar";
        String bucketName   = "my-test-bucket-lior";

        String outputPrefix = stripSlash("s3://" + bucketName + "/output-" + mode + "-" + language);
        String ec2KeyName   = "lior-key";

        String jarKey       = "collocations.jar";
        String s3JarPath    = "s3://" + bucketName + "/" + jarKey;

        // --------------------------------------------------------
        // Upload jar to S3
        // --------------------------------------------------------
        AmazonS3 s3 = AmazonS3ClientBuilder.standard()
                .withRegion(Regions.US_EAST_1)
                .build();

        if (!s3.doesBucketExistV2(bucketName)) {
            s3.createBucket(bucketName);
        }

        s3.putObject(new PutObjectRequest(bucketName, jarKey, new File(localJarPath)));

        // --------------------------------------------------------
        // Dataset paths
        // --------------------------------------------------------
        String bigramInput, unigramInput;

        switch (language) {
            case "eng":
                bigramInput  = "s3://datasets.elasticmapreduce/ngrams/books/20090715/eng-us-all/2gram/data";
                unigramInput = "s3://datasets.elasticmapreduce/ngrams/books/20090715/eng-us-all/1gram/data";
                break;

            case "heb":
                bigramInput  = "s3://datasets.elasticmapreduce/ngrams/books/20090715/heb-all/2gram/data";
                unigramInput = "s3://datasets.elasticmapreduce/ngrams/books/20090715/heb-all/1gram/data";
                break;

            default:
                System.err.println("Unexpected language. Exiting.");
                return;
        }

        // --------------------------------------------------------
        // Run the selected workflow
        // --------------------------------------------------------
        if (mode.equals("noagg")) {
            runNoAggregationWorkflow(s3JarPath, ec2KeyName, outputPrefix,
                    bigramInput, unigramInput, language);
        } else {
            runAggregationWorkflow(s3JarPath, ec2KeyName, outputPrefix,
                    bigramInput, unigramInput, language);
        }
    }

    // ---------------------------------------------------------
    // WORKFLOW A — WITHOUT LOCAL AGGREGATION
    // ---------------------------------------------------------
    private static void runNoAggregationWorkflow(
            String s3JarPath, String ec2KeyName, String outputPrefix,
            String bigramInput, String unigramInput, String language) {

        String bigramOut   = outputPrefix + "/bigrams";
        String unigramOut  = outputPrefix + "/unigrams";
        String join1Out    = outputPrefix + "/join1";
        String join2Out    = outputPrefix + "/join2";
        String llrOut      = outputPrefix + "/llr";
        String top100Out   = outputPrefix + "/top100";
        String logUri      = outputPrefix + "/logs";

        StepConfig step1 = step("BigramCountPerDecade",
                s3JarPath, "collocations.BigramCountPerDecade",
                bigramInput, bigramOut, language);

        StepConfig step2 = step("UnigramCountPerDecade",
                s3JarPath, "collocations.UnigramCountPerDecade",
                unigramInput, unigramOut, language);

        StepConfig step3 = step("JoinJobStep1",
                s3JarPath, "collocations.JoinJobStep1",
                bigramOut, unigramOut, join1Out);

        StepConfig step4 = step("JoinJobStep2",
                s3JarPath, "collocations.JoinJobStep2",
                join1Out, unigramOut, join2Out);

        StepConfig step5 = step("Top100Collocations",
                s3JarPath, "collocations.Top100Collocations",
                join2Out, top100Out);

        launchEMR("NOAGG-" + language, ec2KeyName, logUri, step1, step2, step3, step4, step5);

        System.out.println("★ No-aggregation Top100 stored at: " + top100Out);
    }

    // ---------------------------------------------------------
    // WORKFLOW B — WITH LOCAL AGGREGATION
    // ---------------------------------------------------------
    private static void runAggregationWorkflow(
            String s3JarPath, String ec2KeyName, String outputPrefix,
            String bigramInput, String unigramInput, String language) {

        String step1Out  = outputPrefix + "/step1";
        String step2Out  = outputPrefix + "/step2";
        String top100Out = outputPrefix + "/top100";
        String logUri    = outputPrefix + "/logs";

        StepConfig step1 = step("Step1",
                s3JarPath, "collocations.Step1",
                bigramInput, unigramInput, step1Out, language);

        StepConfig step2 = step("Step2",
                s3JarPath, "collocations.Step2",
                step1Out, step2Out);

        StepConfig step3 = step("Top100Collocations",
                s3JarPath, "collocations.Top100Collocations",
                step2Out, top100Out);

        launchEMR("AGG-" + language, ec2KeyName, logUri, step1, step2, step3);

        System.out.println("★ Aggregation Top100 stored at: " + top100Out);
    }

    // --------------------------------------------------------
    // Launch EMR
    // --------------------------------------------------------
    private static void launchEMR(String name, String keyName, String logUri, StepConfig... steps) {

        JobFlowInstancesConfig instances = new JobFlowInstancesConfig()
                .withInstanceCount(5)
                .withMasterInstanceType("m4.large")
                .withSlaveInstanceType("m4.large")
                .withEc2KeyName(keyName)
                .withKeepJobFlowAliveWhenNoSteps(false)
                .withPlacement(new PlacementType("us-east-1a"));

        AmazonElasticMapReduce emr = AmazonElasticMapReduceClientBuilder.standard()
                .withRegion(Regions.US_EAST_1)
                .build();

        RunJobFlowRequest req = new RunJobFlowRequest()
                .withName(name)
                .withReleaseLabel("emr-5.36.0")
                .withInstances(instances)
                .withSteps(steps)
                .withServiceRole("EMR_DefaultRole")
                .withJobFlowRole("EMR_EC2_DefaultRole")
                .withLogUri(logUri);

        RunJobFlowResult res = emr.runJobFlow(req);

        System.out.println("=====================================");
        System.out.println(" EMR cluster started for workflow: " + name);
        System.out.println(" JobFlowId: " + res.getJobFlowId());
        System.out.println(" Logs: " + logUri);
        System.out.println("=====================================");
    }

    // --------------------------------------------------------
    // Helpers
    // --------------------------------------------------------
    private static StepConfig step(String name, String jarPath, String mainClass, String... args) {
        return new StepConfig()
                .withName(name)
                .withActionOnFailure("TERMINATE_JOB_FLOW")
                .withHadoopJarStep(new HadoopJarStepConfig()
                        .withJar(jarPath)
                        .withMainClass(mainClass)
                        .withArgs(args));
    }

    private static String stripSlash(String s) {
        while (s.endsWith("/")) s = s.substring(0, s.length() - 1);
        return s;
    }
}