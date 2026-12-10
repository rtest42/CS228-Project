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
 * Generates degraded fingerprint images using randomized degradation
 * techniques.
 * <p>
 * This class supports two degradation methods:
 * <ul>
 *     <li>Window: Preserves a randomly positioned rectangular region
 *     while replacing the surrounding pixels with the median border
 *     intensity.</li>
 *     <li>Noise: Adds Gaussian noise to grayscale pixel values.</li>
 * </ul>
 * <p>
 * Random number generation is seeded using the image path and degradation
 * level, ensuring that the same image and level produce reproducible
 * results.
 *
 * @see DegradeCrop
 */
public class DegradeRandom {

    /**
     * Calculates the median grayscale intensity of the border pixels of an image.
     * <p>
     * The border consists of the top, bottom, left, and right edges.
     * The collected pixel values are sorted and the middle value is returned.
     *
     * @param g the one-dimensional array containing grayscale pixel values
     * @param w the width of the image
     * @param h the height of the image
     * @return the median grayscale intensity of the image border
     */
    static int borderMedian(int[] g, int w, int h) {
        int[] b = new int[2 * w + 2 * h];
        int k = 0;
        for (int x = 0; x < w; x++) {
            b[k++] = g[x];
            b[k++] = g[(h - 1) * w + x];
        }
        for (int y = 0; y < h; y++) {
            b[k++] = g[y * w];
            b[k++] = g[y * w + w - 1];
        }
        Arrays.sort(b);
        return b[b.length / 2];
    }

    /**
     * Creates a degraded image by preserving a randomly positioned
     * rectangular window and replacing all pixels outside that window
     * with a specified fill value.
     * <p>
     * The dimensions of the retained window are calculated using the
     * square root of the requested area fraction. Its position is
     * randomly selected within the image boundaries.
     *
     * @param g the one-dimensional array containing grayscale pixel values
     * @param w the width of the image
     * @param h the height of the image
     * @param fraction the fraction of the image area to retain between 0 and 1
     * @param fill the grayscale value used outside the retained window
     * @param rnd the random number generator used to select the window position
     * @return a one-dimensional array containing the degraded grayscale image
     */
    static int[] randomWindow(int[] g, int w, int h, double fraction, int fill, Random rnd) {
        double s = Math.sqrt(fraction);
        int kw = (int) Math.round(w * s), kh = (int) Math.round(h * s);
        int x0 = rnd.nextInt(w - kw + 1), y0 = rnd.nextInt(h - kh + 1);
        int[] out = new int[w * h];
        Arrays.fill(out, fill);
        for (int y = y0; y < y0 + kh; y++)
            if (x0 + kw - x0 >= 0) System.arraycopy(g, y * w + x0, out, y * w + x0, x0 + kw - x0);
        return out;
    }

    /**
     * Adds Gaussian noise to each grayscale pixel in an image.
     * <p>
     * A normally distributed random value with a mean of zero and
     * the specified standard deviation is added to each pixel.
     * Resulting pixel values are rounded to the nearest integer and
     * clamped to the valid grayscale range of 0 to 255.
     *
     * @param g the one-dimensional array containing grayscale pixel values
     * @param sigma the standard deviation of the Gaussian noise
     * @param rnd the random number generator used to generate noise values
     * @return a one-dimensional array containing the noisy grayscale image
     */
    static int[] addNoise(int[] g, double sigma, Random rnd) {
        int[] out = new int[g.length];
        for (int i = 0; i < g.length; i++)
            out[i] = Math.clamp(Math.round(g[i] + rnd.nextGaussian() * sigma), 0, 255);
        return out;
    }

    /**
     * Processes fingerprint images using either random window masking
     * or Gaussian noise addition.
     * <p>
     * The first command-line argument specifies the degradation method:
     * <ul>
     *     <li>{@code window}: Applies randomly positioned rectangular
     *     windows using the specified retained percentages.</li>
     *     <li>{@code noise}: Adds Gaussian noise using the specified
     *     standard deviation values.</li>
     * </ul>
     * <p>
     * Additional arguments specify the degradation levels. If no levels
     * are provided, default values are used depending on the selected method.
     * <p>
     * Generated images are converted to grayscale and saved in separate
     * output directories based on the selected degradation method and level.
     *
     * @param args command-line arguments specifying the degradation method and optional degradation levels
     * @throws IOException if an I/O error occurs while reading or processing files
     * @throws IllegalArgumentException if the degradation method or specified levels are invalid
     */
    static void main(String[] args) throws IOException {
        if (args.length < 1 || !(args[0].equals("window") || args[0].equals("noise")))
            throw new IllegalArgumentException("First argument must be 'window' or 'noise'");
        boolean window = args[0].equals("window");

        double[] levels = args.length > 1
                ? Arrays.stream(args).skip(1).mapToDouble(Double::parseDouble).toArray()
                : (window ? new double[]{80, 60, 40, 30, 20, 10}
                : new double[]{5, 10, 20, 30, 40, 60});
        for (double v : levels) {
            if (window && !(v > 0 && v <= 100))
                throw new IllegalArgumentException("Window percent must be in (0, 100]: " + v);
            if (!window && !(v > 0 && v <= 255))
                throw new IllegalArgumentException("Noise sigma must be in (0, 255]: " + v);
        }

        Path src = Path.of("data/CASIA-FingerprintV5(BMP)");
        Path dstRoot = Path.of("data");
        int subjects = 100;
        String prefix = window ? "CASIA-rwin" : "CASIA-noise";

        List<Path> files = FingerprintFiles.collectBmpFiles(src, subjects);
        System.out.println(files.size() + " source images");

        try (ProgressBar pb = ProgressBar.builder()
                .setTaskName(window ? "Random windows" : "Adding noise")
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
                    int fill = borderMedian(g, w, h);
                    Path rel = src.relativize(p);
                    long pathSeed = rel.toString().replace('\\', '/').hashCode();

                    for (double v : levels) {
                        Random rnd = new Random(pathSeed * 1_000_003L + Double.hashCode(v));
                        int[] out = window ? randomWindow(g, w, h, v / 100.0, fill, rnd)
                                : addNoise(g, v, rnd);
                        Path dst = dstRoot.resolve(prefix + ImageUtils.label(v)).resolve(rel);
                        Files.createDirectories(dst.getParent());
                        ImageIO.write(ImageUtils.toImage(out, w, h), "bmp", dst.toFile());
                    }
                } catch (IOException e) {
                    throw new RuntimeException(p.toString(), e);
                }
                pb.step();
            });
        }
    }
}