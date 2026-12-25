package lsfg.surfacetest;

import android.app.Activity;
import android.graphics.PixelFormat;
import android.os.*;
import android.util.Log;
import android.view.*;

/** Drives the app's real surface_output.cpp on a SurfaceView, step by step; results go to logcat "sotest". */
public class Main extends Activity implements SurfaceHolder.Callback, Choreographer.FrameCallback {
    static { System.loadLibrary("surfacetest"); }
    static native void surface(Surface s, int w, int h, float hz);
    static native void vsync(long ns);
    static native void step(String name, int srcW, int srcH);

    private SurfaceView view;
    private final Handler h = new Handler(Looper.getMainLooper());

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        view = new SurfaceView(this);
        view.getHolder().setFormat(PixelFormat.TRANSLUCENT);
        view.getHolder().addCallback(this);
        setContentView(view);
        Choreographer.getInstance().postFrameCallback(this);
        if (getIntent().hasExtra("leads")) {   // am start ... --ez leads true
            final String[] ms = {"lead 2", "learn", "more, continued", "more, continued 2", "more, continued 3", "lead 3"};
            for (int i = 0; i < ms.length; i++) { final String m = ms[i]; at(i * 10000, () -> step(m, 1638, 756)); }
            at(ms.length * 10000, () -> step("end", 0, 0));
            return;
        }
        at(0, () -> step("steady", 1638, 756));
        at(12000, () -> { step("excluded", 1638, 756); skip(true); });
        at(18000, () -> { skip(false); step("resized", 1000, 500); });
        for (int i = 0; i < 40; i++) { final int k = i; at(23000 + i * 150, () -> view.setVisibility(k % 2 == 0 ? View.GONE : View.VISIBLE)); }
        at(22900, () -> step("surface churn", 1638, 756));
        at(30000, () -> step("after churn", 1638, 756));
        at(34000, () -> { step("end", 0, 0); });
    }
    private void at(long ms, Runnable r) { h.postDelayed(r, ms); }

    private void skip(boolean on) {
        try {
            SurfaceControl.Transaction t = new SurfaceControl.Transaction();
            t.getClass().getMethod("setSkipScreenshot", SurfaceControl.class, boolean.class).invoke(t, view.getSurfaceControl(), on);
            t.apply();
            Log.w("sotest", "skip screenshot on the SurfaceView layer = " + on);
        } catch (Throwable e) { Log.e("sotest", "setSkipScreenshot not available: " + e); }
    }
    @Override public void surfaceCreated(SurfaceHolder s) {}
    @Override public void surfaceChanged(SurfaceHolder s, int f, int w, int hh) { surface(s.getSurface(), w, hh, getDisplay().getRefreshRate()); }
    @Override public void surfaceDestroyed(SurfaceHolder s) { surface(null, 0, 0, 0); }
    @Override public void doFrame(long ns) { vsync(ns); Choreographer.getInstance().postFrameCallback(this); }
}
