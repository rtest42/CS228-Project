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
 * Generates cropped fingerprint images by masking the outer portions
 * of each image while preserving a centered region.
 */
public class DegradeCrop {

    /**
     * Creates a grayscale image that preserves a centered portion of the original value and
     * replaces the remaining pixels with a specified fill value.
     *
     * The retained region is calculated using the square root of the specified fraction so that
     * the retained area approximately matches the requested percentage of the original image.
     *
     * @param g the one-dimensional array containing grayscale pixel values
     * @param w the width of the original image
     * @param h the height of the original image
     * @param fraction the fraction of the image area to retain between 0 and 1
     * @param fill the grayscale value used to fill pixels outside the retained region
     * @return a grayscale image containing the centered retained region with
     * the surrounding area filled with the specified value
     */
    static BufferedImage centerMask(int[] g, int w, int h, double fraction, int fill) {
        double s = Math.sqrt(fraction);
        int kw = (int) Math.round(w * s), kh = (int) Math.round(h * s);
        int x0 = (w - kw) / 2, y0 = (h - kh) / 2;

        BufferedImage out = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
        WritableRaster r = out.getRaster();
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++) {
                boolean inside = x >= x0 && x < x0 + kw && y >= y0 && y < y0 + kh;
                r.setSample(x, y, 0, inside ? g[y * w + x] : fill);
            }
        return out;
    }

    /**
     * Processes fingerprint images by masking their outer regions and preserving different percentages
     * of their centered areas.
     * <p>
     * Source images are converted to grayscale, cropped using specified percentages, and saved to
     * a corresponding output directory.
     *
     * @param args optional command-line arguments specifying the percentages of the image area to retain
     * @throws IOException if an I/O error occurs while reading or processing files
     * @throws IllegalArgumentException if a percentage is not in [1, 100]
     */
    static void main(String[] args) throws IOException {
        Path src = Path.of("data/CASIA-FingerprintV5(BMP)").toAbsolutePath().normalize();
        Path dstRoot = Path.of("data").toAbsolutePath().normalize();
        int subjects = 100;
        int[] percents = args.length > 0
                ? Arrays.stream(args).mapToInt(Integer::parseInt).toArray()
                : new int[]{80, 60, 40, 30, 20, 10};

        for (int pct : percents)
            if (pct <= 0 || pct > 100)
                throw new IllegalArgumentException("Percent must be in 1..100: " + pct);

        List<Path> files = FingerprintFiles.collectBmpFiles(src, subjects);
        System.out.println(files.size() + " source images");

        try (ProgressBar pb = ProgressBar.builder()
                .setTaskName("Degrading fingerprints")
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
                    int fill = DegradeRandom.borderMedian(g, w, h);
                    for (int pct : percents) {
                        Path out = dstRoot.resolve("CASIA-crop" + pct).resolve(src.relativize(p));
                        Files.createDirectories(out.getParent());
                        ImageIO.write(centerMask(g, w, h, pct / 100.0, fill), "bmp", out.toFile());
                    }
                } catch (IOException e) {
                    throw new RuntimeException(p.toString(), e);
                }
                pb.step();
            });
        }
    }
}