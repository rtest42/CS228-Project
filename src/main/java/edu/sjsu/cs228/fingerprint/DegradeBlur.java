package edu.sjsu.cs228.fingerprint;

import me.tongfei.progressbar.ConsoleProgressBarConsumer;
import me.tongfei.progressbar.ProgressBar;
import me.tongfei.progressbar.ProgressBarStyle;

import javax.imageio.ImageIO;
import java.awt.image.*;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.stream.*;

public class DegradeBlur {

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
     * Separable Gaussian blur, edge pixels replicated.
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
                tmp[y * w + x] = convolve(
                        input, k, w, h, x, y, true
                );
            }
        }

        // Vertical pass
        int[] out = new int[w * h];

        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                out[y * w + x] = Math.clamp(
                        Math.round(convolve(tmp, k, w, h, x, y, false)),
                        0, 255
                );
            }
        }

        return out;
    }

    private static float convolve(
            float[] input, float[] kernel,
            int w, int h, int x, int y, boolean horizontal) {

        int radius = kernel.length / 2;
        float acc = 0;

        for (int i = -radius; i <= radius; i++) {
            int xx = horizontal ? Math.clamp(x + i, 0, w - 1) : x;
            int yy = horizontal ? y : Math.clamp(y + i, 0, h - 1);

            acc += kernel[i + radius] * input[yy * w + xx];
        }

        return acc;
    }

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

        List<Path> files;
        try (Stream<Path> walk = Files.walk(src)) {
            files = walk.filter(p -> p.toString().toLowerCase().endsWith(".bmp"))
                    .filter(p -> {
                        String top = src.relativize(p).getName(0).toString();
                        return top.chars().allMatch(Character::isDigit) && Integer.parseInt(top) < subjects;
                    }).sorted().toList();
        }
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