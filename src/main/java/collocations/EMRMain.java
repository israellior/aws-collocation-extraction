package collocations;

import com.amazonaws.AmazonServiceException;
import com.amazonaws.regions.Regions;
import com.amazonaws.services.elasticmapreduce.*;
import com.amazonaws.services.elasticmapreduce.model.*;
import com.amazonaws.services.s3.*;
import com.amazonaws.services.s3.model.*;

import java.io.File;

public class EMRMain {

    public static void main(String[] args) throws Exception {

        if (args.length != 5) {
            System.err.println("Usage: EMRMain <localJarPath> <bucketName> <language> <outputPrefix> <ec2KeyName>");
            System.err.println("Example:");
            System.err.println("  EMRMain target/collocations.jar my-collocations-bucket eng collocations-eng myKey");
            System.exit(1);
        }

        // -----------------------------
        // Parameters
        // -----------------------------
        String localJarPath = args[0];   // local file: target/collocations.jar
        String bucketName   = args[1];   // new S3 bucket name to create
        String language     = args[2];   // eng | heb
        String outputPrefix = stripSlash(args[3]);
        String ec2KeyName   = args[4];

        // S3 object key
        String jarKey = "collocations.jar";
        String s3JarPath = "s3://" + bucketName + "/" + jarKey;

        // -----------------------------
        // 1. Create S3 bucket if missing
        // -----------------------------
        AmazonS3 s3 = AmazonS3ClientBuilder.standard()
                .withRegion(Regions.US_EAST_1)
                .build();

        if (!s3.doesBucketExistV2(bucketName)) {
            System.out.println("[S3] Creating bucket: " + bucketName);
            s3.createBucket(bucketName);
        } else {
            System.out.println("[S3] Bucket already exists: " + bucketName);
        }

        // -----------------------------
        // 2. Upload JAR automatically
        // -----------------------------
        System.out.println("[S3] Uploading JAR: " + localJarPath + " → " + s3JarPath);
        File jarFile = new File(localJarPath);
        if (!jarFile.exists()) {
            System.err.println("ERROR: Local JAR file does not exist: " + localJarPath);
            System.exit(1);
        }

        s3.putObject(new PutObjectRequest(bucketName, jarKey, jarFile));
        System.out.println("[S3] Upload completed.");

        // -----------------------------
        // 3. Determine the dataset paths
        // -----------------------------
        String bigramInput;
        String unigramInput;

        if (language.equals("eng")) {
            bigramInput  = "s3://datasets.elasticmapreduce/ngrams/books/20090715/eng-us-all/2gram/data";
            unigramInput = "s3://datasets.elasticmapreduce/ngrams/books/20090715/eng-us-all/1gram/data";
        } else if (language.equals("heb")) {
            bigramInput  = "s3://datasets.elasticmapreduce/ngrams/books/20090715/heb-all/2gram/data";
            unigramInput = "s3://datasets.elasticmapreduce/ngrams/books/20090715/heb-all/1gram/data";
        } else {
            System.err.println("Invalid language: " + language);
            System.exit(1);
            return;
        }

        // Output folders
        String bigramOut  = outputPrefix + "/bigrams";
        String unigramOut = outputPrefix + "/unigrams";
        String joinOut    = outputPrefix + "/joined";
        String llrOut     = outputPrefix + "/llr";
        String top100Out  = outputPrefix + "/top100";
        String logUri     = outputPrefix + "/logs";

        // -----------------------------
        // 4. Define EMR steps
        // -----------------------------
        StepConfig step1 = step("BigramCountPerDecade",
                s3JarPath, "collocations.BigramCountPerDecade",
                bigramInput, bigramOut, language);

        StepConfig step2 = step("UnigramCountPerDecade",
                s3JarPath, "collocations.UnigramCountPerDecade",
                unigramInput, unigramOut, language);

        StepConfig step3 = step("JoinJob",
                s3JarPath, "collocations.JoinJob",
                bigramOut, unigramOut, joinOut);

        StepConfig step4 = step("LLRJob",
                s3JarPath, "collocations.LLRJob",
                joinOut, llrOut);

        StepConfig step5 = step("Top100Collocations",
                s3JarPath, "collocations.Top100Collocations",
                llrOut, top100Out);

        // -----------------------------
        // 5. EMR instance config
        // -----------------------------
        JobFlowInstancesConfig instances = new JobFlowInstancesConfig()
                .withInstanceCount(5)
                .withMasterInstanceType("m4.large")
                .withSlaveInstanceType("m4.large")
                .withEc2KeyName(ec2KeyName)
                .withKeepJobFlowAliveWhenNoSteps(false)
                .withPlacement(new PlacementType("us-east-1a"));

        // -----------------------------
        // 6. Create EMR cluster
        // -----------------------------
        AmazonElasticMapReduce emr = AmazonElasticMapReduceClientBuilder.standard()
                .withRegion(Regions.US_EAST_1)
                .build();

        RunJobFlowRequest request = new RunJobFlowRequest()
                .withName("Collocations-" + language)
                .withReleaseLabel("emr-5.36.0")
                .withInstances(instances)
                .withSteps(step1, step2, step3, step4, step5)
                .withServiceRole("EMR_DefaultRole")
                .withJobFlowRole("EMR_EC2_DefaultRole")
                .withLogUri(logUri);

        RunJobFlowResult result = emr.runJobFlow(request);

        System.out.println("=====================================");
        System.out.println(" EMR cluster started!");
        System.out.println(" JobFlowId: " + result.getJobFlowId());
        System.out.println(" Logs: " + logUri);
        System.out.println(" Final Top100: " + top100Out);
        System.out.println("=====================================");
    }


    private static StepConfig step(String name, String jarPath, String mainClass, String... args) {
        return new StepConfig()
                .withName(name)
                .withActionOnFailure("TERMINATE_JOB_FLOW")
                .withHadoopJarStep(
                        new HadoopJarStepConfig()
                                .withJar(jarPath)
                                .withMainClass(mainClass)
                                .withArgs(args)
                );
    }

    private static String stripSlash(String s) {
        while (s.endsWith("/")) s = s.substring(0, s.length() - 1);
        return s;
    }
}
