package app.transcrypting.mobile;

import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.Message;
import android.os.Messenger;
import android.os.ParcelFileDescriptor;
import android.os.RemoteException;
import android.speech.SpeechRecognizer;

import java.io.File;
import java.io.IOException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;

final class PixelBoardNemotron {
    private static final ComponentName SERVICE = new ComponentName("com.akshaykadam.pixelboard",
            "com.akshaykadam.pixelboard.extension.advancedvoice.NemotronDictationService");
    private static final int TRANSCRIBE_WAV = 4;
    private static final int RESULT = 2;
    private static final int ERROR = 3;
    private static final int PROGRESS = 4;
    private static final int TEXT = 5;

    static boolean available(Context context) {
        return NemotronDictationService.remoteAvailable(context, "com.akshaykadam.pixelboard.nemotron");
    }

    static Nemotron.Transcription transcribe(Context context, File wav, Nemotron.Progress progress)
            throws IOException {
        var connected = new CompletableFuture<IBinder>();
        var responses = new LinkedBlockingQueue<Message>();
        var listener = new Messenger(new Handler(Looper.getMainLooper(), message -> {
            responses.add(Message.obtain(message));
            return true;
        }));
        var connection = new ServiceConnection() {
            @Override public void onServiceConnected(ComponentName name, IBinder binder) {
                connected.complete(binder);
            }

            @Override public void onServiceDisconnected(ComponentName name) {
                unavailable();
            }

            @Override public void onBindingDied(ComponentName name) {
                unavailable();
            }

            @Override public void onNullBinding(ComponentName name) {
                unavailable();
            }

            private void unavailable() {
                connected.completeExceptionally(new IOException("Nemotron se desconectó de PixelBoard."));
                responses.add(Message.obtain(null, ERROR, SpeechRecognizer.ERROR_SERVER_DISCONNECTED, 0));
            }
        };

        if (!context.bindService(new Intent().setComponent(SERVICE), connection, Context.BIND_AUTO_CREATE)) {
            throw new IOException("Nemotron ya no está disponible en PixelBoard.");
        }
        try {
            var endpoint = new Messenger(connected.get(10, TimeUnit.SECONDS));
            try (var input = ParcelFileDescriptor.open(wav, ParcelFileDescriptor.MODE_READ_ONLY)) {
                Message request = Message.obtain(null, TRANSCRIBE_WAV);
                request.replyTo = listener;
                request.getData().putParcelable("audio", input);
                endpoint.send(request);
            }

            var transcript = new StringBuilder();
            while (true) {
                Message response = responses.poll(2, TimeUnit.MINUTES);
                if (response == null) throw new TimeoutException();
                try {
                    switch (response.what) {
                        case PROGRESS -> progress.update(response.arg1);
                        case TEXT -> transcript.append(response.getData().getString("text", ""));
                        case RESULT -> {
                            return new Nemotron.Transcription(transcript.toString(),
                                    response.getData().getDouble("audioSeconds"),
                                    response.getData().getLong("modelLoadMs"));
                        }
                        case ERROR -> throw new IOException(response.arg1 == SpeechRecognizer.ERROR_RECOGNIZER_BUSY
                                ? "Nemotron está ocupado en PixelBoard. Intenta de nuevo."
                                : "PixelBoard no pudo transcribir este audio.");
                    }
                } finally {
                    response.recycle();
                }
            }
        } catch (InterruptedException cancelled) {
            Thread.currentThread().interrupt();
            throw new IOException("Operación interrumpida.", cancelled);
        } catch (ExecutionException | RemoteException | TimeoutException unavailable) {
            throw new IOException("Nemotron no respondió desde PixelBoard.", unavailable);
        } finally {
            context.unbindService(connection);
        }
    }
}
