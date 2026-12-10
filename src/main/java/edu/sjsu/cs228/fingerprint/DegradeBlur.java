package edu.sjsu.cs228.fingerprint;

import me.tongfei.progressbar.ConsoleProgressBarConsumer;
import me.tongfei.progressbar.ProgressBar;
import me.tongfei.progressbar.ProgressBarStyle;

import javax.imageio.ImageIO;
import java.awt.image.*;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;

/**
 * Generates blurred versions of fingerprint images using Gaussian blur.
 */
public class DegradeBlur {

    /**
     * Generates a normalized one-dimensional Gaussian kernel.
     * <p>
     * The kernel radius is determined by three times the standard deviation,
     * and its values are normalized so that their sum equals 1.
     *
     * @param sigma the standard deviation of the Gaussian distribution
     * @return a normalized Gaussian kernel
     */
    static float[] kernel(double sigma) {
        int radius = (int) Math.ceil(3 * sigma);
        float[] k = new float[2 * radius + 1];
        double sum = 0;
        for (int i = -radius; i <= radius; i++) {
            double v = Math.exp(-(i * i) / (2 * sigma * sigma));
            k[i + radius] = (float) v;
            sum += v;
        }
        for (int i = 0; i < k.length; i++) k[i] /= (float) sum;
        return k;
    }

    /**
     * Applies a separable Gaussian blur to a grayscale image.
     * <p>
     * The blur is first done horizontally and then vertically.
     * Edge pixels are replicated when the convolution extends beyond
     * the image boundaries.
     * <p>
     * The resulting pixel values are rounded to the nearest integer
     * and clamped to the range [0, 255].
     *
     * @param g the one-dimensional array containing grayscale pixel values
     * @param w the width of the image
     * @param h the height of the image
     * @param sigma the standard deviation used to generate the Gaussian kernel
     * @return a one-dimensional array containing the blurred grayscale pixels
     */
    static int[] blur(int[] g, int w, int h, double sigma) {
        float[] k = kernel(sigma);

        float[] input = new float[g.length];
        for (int i = 0; i < g.length; i++) {
            input[i] = g[i];
        }

        float[] tmp = new float[w * h];

        // Horizontal pass
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                tmp[y * w + x] = convolve(input, k, w, h, x, y, true);
            }
        }

        // Vertical pass
        int[] out = new int[w * h];

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                out[y * w + x] = Math.clamp(Math.round(convolve(tmp, k, w, h, x, y, false)), 0, 255);
            }
        }

        return out;
    }

    /**
     * Performs a one-dimensional convolution on an image using the specified kernel.
     * <p>
     * Convolution is performed horizontally or vertically.
     * Coordinates outside the image boundaries are clamped to the nearest valid pixel, replicating edge pixels.
     *
     * @param input the image pixel values to process
     * @param kernel the Gaussian convolution kernel
     * @param w the image width
     * @param h the image height
     * @param x the horizontal coordinate of the pixel
     * @param y the vertical coordinate of the pixel.
     * @param horizontal {@code true} for horizontal convolution; {@code false} for vertical convolution
     * @return the convolved pixel value
     */
    private static float convolve(float[] input, float[] kernel, int w, int h, int x, int y, boolean horizontal) {
        int radius = kernel.length / 2;
        float acc = 0;

        for (int i = -radius; i <= radius; i++) {
            int xx = horizontal ? Math.clamp(x + i, 0, w - 1) : x;
            int yy = horizontal ? y : Math.clamp(y + i, 0, h - 1);
            acc += kernel[i + radius] * input[yy * w + xx];
        }

        return acc;
    }

    /**
     * Processes fingerprint images by applying Gaussian blur with one or more specified sigma values.
     * <p>
     * Source images are converted to grayscale, blurred using specified sigma values, and saved to
     * a corresponding output directory.
     *
     * @param args optional command-line arguments specifying Gaussian sigma values
     * @throws IOException if an I/O error occurs while reading or processing files
     * @throws IllegalArgumentException if a sigma value is not in the range (0, 20]
     */
    static void main(String[] args) throws IOException {
        Path src = Path.of("data/CASIA-FingerprintV5(BMP)");
        Path dstRoot = Path.of("data");
        int subjects = 100;
        double[] sigmas = args.length > 0
                ? Arrays.stream(args).mapToDouble(Double::parseDouble).toArray()
                : new double[]{0.5, 1, 1.5, 2, 3, 4};

        for (double s : sigmas)
            if (!(s > 0 && s <= 20))
                throw new IllegalArgumentException("Sigma must be in (0, 20]: " + s);

        List<Path> files = FingerprintFiles.collectBmpFiles(src, subjects);
        System.out.println(files.size() + " source images");

        try (ProgressBar pb = ProgressBar.builder()
                .setTaskName("Blurring fingerprints")
                .setInitialMax(files.size())
                .setMaxRenderedLength(128)
                .setConsumer(new ConsoleProgressBarConsumer(System.out))
                .setStyle(ProgressBarStyle.UNICODE_BLOCK)
                .build()) {

            files.parallelStream().forEach(p -> {
                try {
                    BufferedImage img = ImageIO.read(p.toFile());
                    int w = img.getWidth(), h = img.getHeight();
                    int[] g = ImageUtils.toGray(img);
                    for (double s : sigmas) {
                        Path out = dstRoot.resolve("CASIA-blur" + ImageUtils.label(s)).resolve(src.relativize(p));
                        Files.createDirectories(out.getParent());
                        ImageIO.write(ImageUtils.toImage(blur(g, w, h, s), w, h), "bmp", out.toFile());
                    }
                } catch (IOException e) {
                    throw new RuntimeException(p.toString(), e);
                }
                pb.step();
            });
        }
    }
}