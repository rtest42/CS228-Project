
package edu.sjsu.cs228.fingerprint;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class DegradeExperimentTest {

    private static final Path DEFAULT_SRC =
            Path.of("src/test/resources/fingerprints");

    private static final Path DEFAULT_DST =
            Path.of("target/test-degraded");

    private static final double[] BLUR_SIGMAS =
            ExperimentConfig.getDoubles("blur.sigmas");

    private static final double[] CROP_PERCENTS =
            ExperimentConfig.getDoubles("crop.percents");

    private static final double[] WINDOW_PERCENTS =
            ExperimentConfig.getDoubles("window.percents");

    private static final double[] NOISE_SIGMAS =
            ExperimentConfig.getDoubles("noise.sigmas");

    private static final long SEED =
            ExperimentConfig.getLong("seed");

    public static void run(Path src, Path dst) throws IOException {

        if (!Files.isDirectory(src)) {
            throw new IllegalArgumentException(
                    "Source directory does not exist: " + src
            );
        }

        List<Path> files;

        try (Stream<Path> walk = Files.walk(src)) {
            files = walk
                    .filter(Files::isRegularFile)
                    .filter(DegradeExperimentTest::isSupportedImage)
                    .sorted()
                    .toList();
        }

        if (files.isEmpty()) {
            throw new IllegalStateException(
                    "No supported images found in " + src
            );
        }

        System.out.println("Found " + files.size() + " images.");

        for (Path file : files) {
            BufferedImage img = ImageIO.read(file.toFile());

            if (img == null) {
                throw new IOException("Could not read image: " + file);
            }

            int w = img.getWidth();
            int h = img.getHeight();

            int[] gray = DegradeBlur.toGray(img);

            Path relative = src.relativize(file);

            System.out.println("Processing: " + relative);

            // 1. Gaussian blur
            for (double sigma : BLUR_SIGMAS) {
                int[] result = DegradeBlur.blur(gray, w, h, sigma);

                save(result, w, h, dst.resolve(
                        "blur" + label(sigma)).resolve(relative));
            }

            // 2. Center crop / masking
            int fill = DegradeCrop.borderMedian(gray, w, h);

            for (double percent : CROP_PERCENTS) {
                BufferedImage result = DegradeCrop.centerMask(
                        gray, w, h, percent / 100.0, fill
                );

                save(result, dst.resolve(
                        "crop" + percent).resolve(relative));
            }

            // 3. Random windows
            for (double percent : WINDOW_PERCENTS) {
                long seed = seedFor(relative, percent, "window");
                Random random = new Random(seed);

                int windowFill = DegradeRandom.borderMedian(gray, w, h);

                int[] result = DegradeRandom.randomWindow(
                        gray, w, h, percent / 100.0,
                        windowFill, random
                );

                save(result, w, h, dst.resolve(
                                "random-window" + label(percent))
                        .resolve(relative));
            }

            // 4. Gaussian noise
            for (double sigma : NOISE_SIGMAS) {
                long seed = seedFor(relative, sigma, "noise");
                Random random = new Random(seed);

                int[] result = DegradeRandom.addNoise(
                        gray, sigma, random
                );

                save(result, w, h, dst.resolve(
                                "noise" + label(sigma))
                        .resolve(relative));
            }
        }

        System.out.println("Degradation experiment completed.");
    }

    private static boolean isSupportedImage(Path path) {
        String name = path.getFileName()
                .toString()
                .toLowerCase(Locale.ROOT);

        return name.endsWith(".png")
                || name.endsWith(".tif")
                || name.endsWith(".tiff");
    }

    private static long seedFor(
            Path relative,
            double level,
            String method
    ) {
        return SEED
                + relative.toString().replace('\\', '/').hashCode()
                * 1_000_003L
                + Double.hashCode(level)
                + method.hashCode();
    }

    private static String label(double value) {
        return value == Math.floor(value)
                ? String.valueOf((int) value)
                : String.valueOf(value);
    }

    private static void save(
            int[] pixels,
            int w,
            int h,
            Path output
    ) throws IOException {
        save(DegradeBlur.toImage(pixels, w, h), output);
    }

    private static void save(
            BufferedImage image,
            Path output
    ) throws IOException {
        Files.createDirectories(output.getParent());

        if (!ImageIO.write(image, "TIFF", output.toFile())) {
            throw new IOException("No TIFF writer available.");
        }
    }

    @Test
    void testDegradation() throws IOException {
        // Remove old generated images
        if (Files.exists(DEFAULT_DST)) {
            try (Stream<Path> walk = Files.walk(DEFAULT_DST)) {
                for (Path path : walk.sorted(Comparator.reverseOrder()).toList()) {
                    Files.delete(path);
                }
            }
        }

        // Generate degraded images
        run(DEFAULT_SRC, DEFAULT_DST);

        // Verify output directories
        assertTrue(Files.isDirectory(DEFAULT_DST.resolve("blur0.5")));
        assertTrue(Files.isDirectory(DEFAULT_DST.resolve("crop80.0")));
        assertTrue(Files.isDirectory(DEFAULT_DST.resolve("random-window80")));
        assertTrue(Files.isDirectory(DEFAULT_DST.resolve("noise5")));
    }
}
