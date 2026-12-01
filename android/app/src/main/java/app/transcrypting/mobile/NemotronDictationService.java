package app.transcrypting.mobile;

import android.app.Service;
import android.content.ContentProvider;
import android.content.ContentValues;
import android.content.Context;
import android.content.Intent;
import android.database.Cursor;
import android.net.Uri;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.ParcelFileDescriptor;
import android.os.RemoteException;
import android.os.SystemClock;
import android.os.Process;
import android.speech.SpeechRecognizer;
import android.util.Log;

import java.io.File;
import java.io.IOException;
import java.io.RandomAccessFile;
import java.util.Arrays;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public final class NemotronDictationService extends Service {
    private static final String TAG = "NemotronDictation";
    private static final String MODEL_TYPE = "application/vnd.nemotron.es-7691099";
    private static final int START = 1;
    private static final int READY = 1;
    private static final int RESULT = 2;
    private static final int ERROR = 3;
    private static final int MAX_CAPTURE_SECONDS = 5 * 60;
    private static final int MAX_PCM_BYTES = WavRecorder.SAMPLE_RATE * 2 * MAX_CAPTURE_SECONDS;
    private static final long CAPTURE_TIMEOUT_MS = (MAX_CAPTURE_SECONDS + 5) * 1000L;

    private final ExecutorService captureWorker = Executors.newSingleThreadExecutor();
    private final Handler main = new Handler(Looper.getMainLooper(), this::handleRequest);
    private final Messenger messenger = new Messenger(main);
    private ParcelFileDescriptor.AutoCloseInputStream active;

    @Override
    public IBinder onBind(Intent intent) {
        return messenger.getBinder();
    }

    private boolean handleRequest(Message message) {
        Messenger client = message.replyTo;
        if (message.what != START || client == null) return false;
        if (message.sendingUid != Process.myUid()) {
            String[] packages = getPackageManager().getPackagesForUid(message.sendingUid);
            if (packages == null || !Arrays.asList(packages).contains("com.akshaykadam.pixelboard")) {
                reply(client, ERROR, SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS, "");
                return true;
            }
        }
        if (!(message.getData().getParcelable("audio") instanceof ParcelFileDescriptor pipe)) {
            reply(client, ERROR, SpeechRecognizer.ERROR_AUDIO, "");
            return true;
        }
        var input = new ParcelFileDescriptor.AutoCloseInputStream(pipe);
        Nemotron model = Nemotron.getInstance(getFilesDir());
        if (active != null) {
            close(input);
            reply(client, ERROR, SpeechRecognizer.ERROR_RECOGNIZER_BUSY, "");
        } else if (!model.installed()) {
            close(input);
            reply(client, ERROR, SpeechRecognizer.ERROR_LANGUAGE_UNAVAILABLE, "");
        } else {
            active = input;
            if (reply(client, READY, 0, "")) {
                main.postAtTime(() -> {
                    close(input);
                    finish(input, client, ERROR, SpeechRecognizer.ERROR_SPEECH_TIMEOUT, "");
                }, input, SystemClock.uptimeMillis() + CAPTURE_TIMEOUT_MS);
                captureWorker.execute(() -> receive(input, client, model));
            } else {
                active = null;
                close(input);
            }
        }
        return true;
    }

    private void receive(ParcelFileDescriptor.AutoCloseInputStream input, Messenger client, Nemotron model) {
        File audio = null;
        try (input) {
            audio = File.createTempFile("dictation-", ".wav", getCacheDir());
            try (RandomAccessFile wav = new RandomAccessFile(audio, "rw")) {
                wav.seek(WavRecorder.HEADER_BYTES);
                byte[] buffer = new byte[8192];
                int bytes = 0;
                while (bytes < MAX_PCM_BYTES) {
                    int count = input.read(buffer, 0, Math.min(buffer.length, MAX_PCM_BYTES - bytes));
                    if (count == -1) break;
                    if (bytes == 0 && !model.loaded()) Nemotron.WORKER.execute(() -> preload(model));
                    wav.write(buffer, 0, count);
                    bytes += count;
                }
                if (bytes == 0) {
                    fail(input, client, SpeechRecognizer.ERROR_NO_MATCH);
                    return;
                }
                if ((bytes & 1) != 0) throw new IOException("Incomplete PCM sample");
                wav.seek(0);
                wav.write(WavRecorder.header(bytes));
            }
            main.removeCallbacksAndMessages(input);
            File captured = audio;
            long stoppedAt = SystemClock.elapsedRealtime();
            Nemotron.WORKER.execute(() -> transcribe(input, client, model, captured, stoppedAt));
            audio = null;
        } catch (IOException | RuntimeException error) {
            Log.d(TAG, "Dictation stream ended: " + error.getMessage());
            fail(input, client, SpeechRecognizer.ERROR_AUDIO);
        } finally {
            if (audio != null) audio.delete();
        }
    }

    private static void preload(Nemotron model) {
        try {
            long loadMs = model.load();
            if (loadMs > 0) Log.i(TAG, "Nemotron preloaded during dictation in " + loadMs + " ms");
        } catch (RuntimeException | LinkageError | OutOfMemoryError error) {
            Log.w(TAG, "Nemotron preload failed", error);
        }
    }

    private void transcribe(ParcelFileDescriptor.AutoCloseInputStream input, Messenger client,
            Nemotron model, File audio, long stoppedAt) {
        try {
            Nemotron.Transcription result = model.transcribe(audio, ignored -> {});
            Log.i(TAG, "Nemotron dictation: audio=" + result.audioSeconds() + "s, load="
                    + result.modelLoadMs() + "ms, after stop="
                    + (SystemClock.elapsedRealtime() - stoppedAt) + "ms");
            if (result.text().trim().isEmpty()) fail(input, client, SpeechRecognizer.ERROR_NO_MATCH);
            else main.post(() -> finish(input, client, RESULT, 0, result.text()));
        } catch (IOException | RuntimeException | LinkageError | OutOfMemoryError error) {
            Log.w(TAG, "Nemotron dictation failed", error);
            fail(input, client, SpeechRecognizer.ERROR_SERVER);
        } finally {
            audio.delete();
        }
    }

    private void fail(ParcelFileDescriptor.AutoCloseInputStream input, Messenger client, int error) {
        main.post(() -> finish(input, client, ERROR, error, ""));
    }

    private void finish(ParcelFileDescriptor.AutoCloseInputStream input, Messenger client,
            int message, int error, String text) {
        if (active != input) return;
        active = null;
        main.removeCallbacksAndMessages(input);
        reply(client, message, error, text);
    }

    private static boolean reply(Messenger client, int what, int error, String text) {
        Message response = Message.obtain(null, what, error, 0);
        if (!text.isEmpty()) response.getData().putString("text", text);
        try {
            client.send(response);
            return true;
        } catch (RemoteException disconnected) {
            return false;
        }
    }

    @Override
    public void onDestroy() {
        if (active != null) {
            main.removeCallbacksAndMessages(active);
            close(active);
        }
        active = null;
        captureWorker.shutdown();
        super.onDestroy();
    }

    private static void close(ParcelFileDescriptor.AutoCloseInputStream input) {
        try {
            input.close();
        } catch (IOException ignored) {
        }
    }
    static boolean remoteAvailable(Context context, String authority) {
        try {
            Uri model = Uri.parse("content://" + authority + "/model");
            return MODEL_TYPE.equals(context.getContentResolver().getType(model));
        } catch (RuntimeException unavailable) {
            return false;
        }
    }

    public static final class Status extends ContentProvider {
        @Override public boolean onCreate() { return true; }

        @Override public String getType(Uri uri) {
            Context context = getContext();
            return "/model".equals(uri.getPath()) && context != null
                    && Nemotron.getInstance(context.getFilesDir()).installed() ? MODEL_TYPE : null;
        }

        @Override public Cursor query(Uri uri, String[] projection, String selection, String[] args,
                String order) { return null; }
        @Override public Uri insert(Uri uri, ContentValues values) { throw new UnsupportedOperationException(); }
        @Override public int update(Uri uri, ContentValues values, String selection, String[] args) { throw new UnsupportedOperationException(); }
        @Override public int delete(Uri uri, String selection, String[] args) { throw new UnsupportedOperationException(); }
    }
}
