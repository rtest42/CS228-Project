package edu.sjsu.cs228.fingerprint;

import org.junit.jupiter.api.Test;

class FingerprintPipelineTest {

    @Test
    void testCompleteFingerprintPipeline() throws Exception {

        // 1. Generate degraded images
        new DegradeExperimentTest().testDegradation();

        // 2. Import images
        new FingerprintImporterTest().testFingerprintImport();

        // 3. Evaluate fingerprints
        new FingerprintEvaluatorTest().testFingerprintEvaluation();
    }
}
