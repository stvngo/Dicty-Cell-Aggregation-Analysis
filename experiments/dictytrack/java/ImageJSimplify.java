// Exact ImageJ/TrackMate contour simplification evaluated with the JVM's own Math
// (fdlibm atan2 differs from glibc in the last bit, which decides floor() at x/y = 0).
// Code copied from ij/gui/Roi.java (getInterpolatedPolygon, lineCircleIntersection) and
// fiji/plugin/trackmate/detection/MaskUtils.java (douglasPeucker, simplify).
// Run: java ImageJSimplify.java < in.txt > out.txt
// in : one polygon per line: "<id> <n> x0 y0 x1 y1 ..." (integer outline vertices)
// out: "<id> <m> fx0 fy0 ..." float32 values printed with Float.toString (round-trips)
import java.io.*;
import java.util.*;

public class ImageJSimplify {
    static double[] lineCircleIntersection(double ax, double ay, double bx, double by, double cx, double cy, double rad, boolean ignoreOutside) {
        double dxAC = cx - ax; double dyAC = cy - ay;
        double lenAC = Math.sqrt(dxAC * dxAC + dyAC * dyAC);
        double dxAB = bx - ax; double dyAB = by - ay;
        double xB2 = Math.sqrt(dxAB * dxAB + dyAB * dyAB);
        double phi1 = Math.atan2(dyAB, dxAB);
        double phi2 = Math.atan2(dyAC, dxAC);
        double phi3 = phi1 - phi2;
        double xC2 = lenAC * Math.cos(phi3);
        double yC2 = lenAC * Math.sin(phi3);
        if (Math.abs(yC2) > rad) return new double[0];
        double halfChord = Math.sqrt(rad * rad - yC2 * yC2);
        double sectOne = xC2 - halfChord;
        double sectTwo = xC2 + halfChord;
        double[] xy = new double[4]; int ptr = 0;
        if ((sectOne >= 0 && sectOne <= xB2) || !ignoreOutside) { xy[ptr++] = Math.cos(phi1) * sectOne + ax; xy[ptr++] = Math.sin(phi1) * sectOne + ay; }
        if ((sectTwo >= 0 && sectTwo <= xB2) || !ignoreOutside) { xy[ptr++] = Math.cos(phi1) * sectTwo + ax; xy[ptr++] = Math.sin(phi1) * sectTwo + ay; }
        if (halfChord == 0 && ptr > 2) ptr = 2;
        return Arrays.copyOf(xy, ptr);
    }

    static float[][] interpolate(float[] xp, float[] yp, double interval) {
        int npoints = xp.length + 1;
        float[] px = Arrays.copyOf(xp, npoints); px[npoints - 1] = px[0];
        float[] py = Arrays.copyOf(yp, npoints); py[npoints - 1] = py[0];
        double length = 0;
        for (int i = 0; i < npoints - 1; i++) { double dx = px[i + 1] - px[i], dy = py[i + 1] - py[i]; length += Math.sqrt(dx * dx + dy * dy); }
        int npoints2 = (int) (10 + (length * 1.5) / interval);
        double[] dX = new double[npoints2]; double[] dY = new double[npoints2];
        dX[0] = px[0]; dY[0] = py[0];
        int src = 0, dst = 0; double xA = px[0], yA = py[0];
        while (src < npoints - 1) {
            double xC = dX[dst], yC = dY[dst];
            double xB = px[src + 1], yB = py[src + 1];
            double[] it = lineCircleIntersection(xA, yA, xB, yB, xC, yC, interval, true);
            if (it.length >= 2) { xA = it[0]; yA = it[1]; dst++; dX[dst] = xA; dY[dst] = yA; }
            else { src++; xA = px[src]; yA = py[src]; }
        }
        dst++; dX[dst] = px[npoints - 1]; dY[dst] = py[npoints - 1]; dst++;
        dst--; // remove closing point
        float[][] out = new float[2][dst];
        for (int j = 0; j < dst; j++) { out[0][j] = (float) dX[j]; out[1][j] = (float) dY[j]; }
        return out;
    }

    static double d2(double vx, double vy, double wx, double wy) { double a = vx - wx, b = vy - wy; return a * a + b * b; }
    static double seg2(double px, double py, double vx, double vy, double wx, double wy) {
        double l2 = d2(vx, vy, wx, wy);
        if (l2 == 0) return d2(px, py, vx, vy);
        double t = ((px - vx) * (wx - vx) + (py - vy) * (wy - vy)) / l2;
        if (t < 0) return d2(px, py, vx, vy);
        if (t > 1) return d2(px, py, wx, wy);
        return d2(px, py, (vx + t * (wx - vx)), (vy + t * (wy - vy)));
    }
    static void dp(List<double[]> l, int s, int e, double eps, List<double[]> res) {
        double dmax = 0; int index = 0; int start = s, end = e - 1;
        for (int i = start + 1; i < end; i++) {
            double d = Math.sqrt(seg2(l.get(i)[0], l.get(i)[1], l.get(start)[0], l.get(start)[1], l.get(end)[0], l.get(end)[1]));
            if (d > dmax) { index = i; dmax = d; }
        }
        if (dmax > eps) { dp(l, s, index, eps, res); dp(l, index, e, eps, res); }
        else { if ((end - start) > 0) { res.add(l.get(start)); res.add(l.get(end)); } else res.add(l.get(start)); }
    }

    public static void main(String[] args) throws IOException {
        BufferedReader br = new BufferedReader(new InputStreamReader(System.in), 1 << 20);
        PrintWriter pw = new PrintWriter(new BufferedWriter(new OutputStreamWriter(System.out), 1 << 20));
        String line;
        while ((line = br.readLine()) != null) {
            if (line.isEmpty()) continue;
            String[] t = line.trim().split(" ");
            String id = t[0]; int n = Integer.parseInt(t[1]);
            float[] x = new float[n], y = new float[n];
            for (int i = 0; i < n; i++) { x[i] = Integer.parseInt(t[2 + 2 * i]); y[i] = Integer.parseInt(t[3 + 2 * i]); }
            float[][] ip = interpolate(x, y, 2.0);
            List<double[]> pts = new ArrayList<>();
            for (int i = 0; i < ip[0].length; i++) pts.add(new double[] { ip[0][i], ip[1][i] });
            List<double[]> res = new ArrayList<>();
            dp(pts, 0, pts.size(), 0.5, res);
            StringBuilder sb = new StringBuilder(); sb.append(id).append(' ').append(res.size());
            for (double[] p : res) sb.append(' ').append(Float.toString((float) p[0])).append(' ').append(Float.toString((float) p[1]));
            pw.println(sb);
        }
        pw.flush();
    }
}
