package app.transcrypting.mobile;

import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.net.Uri;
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
import java.util.function.Consumer;

final class PixelBoardNemotron {
    private static final ComponentName SERVICE = new ComponentName("com.akshaykadam.pixelboard",
            "com.akshaykadam.pixelboard.extension.advancedvoice.NemotronDictationService");
    private static final ComponentName TEXT_SERVICE = new ComponentName("com.akshaykadam.pixelboard",
            "com.akshaykadam.pixelboard.extension.advancedvoice.LocalTextService");
    private static final int ASK = 1;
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
        return exchange(context, SERVICE, (endpoint, listener, responses) -> {
            try (var input = ParcelFileDescriptor.open(wav, ParcelFileDescriptor.MODE_READ_ONLY)) {
                Message request = Message.obtain(null, TRANSCRIBE_WAV);
                request.replyTo = listener;
                request.getData().putParcelable("audio", input);
                endpoint.send(request);
            }

            var transcript = new StringBuilder();
            while (true) {
                Message response = receive(responses, 120);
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
        });
    }

    static boolean textAvailable(Context context) {
        try {
            Uri uri = Uri.parse("content://com.akshaykadam.pixelboard.nemotron/text");
            return "application/vnd.pixelboard.lfm2.5-350m".equals(context.getContentResolver().getType(uri));
        } catch (RuntimeException unavailable) {
            return false;
        }
    }

    static String ask(Context context, String prompt, Consumer<String> update) throws IOException {
        return exchange(context, TEXT_SERVICE, (endpoint, listener, responses) -> {
            Message request = Message.obtain(null, ASK);
            request.replyTo = listener;
            request.getData().putString("text", prompt);
            endpoint.send(request);
            while (true) {
                Message response = receive(responses, 60);
                try {
                    String text = response.getData().getString("text", "");
                    switch (response.what) {
                        case TEXT -> update.accept(text);
                        case RESULT -> { return text; }
                        case ERROR -> throw new IOException(text.isEmpty() ? "PixelBoard se desconectó." : text);
                    }
                } finally {
                    response.recycle();
                }
            }
        });
    }

    private interface Exchange<T> {
        T run(Messenger endpoint, Messenger listener, LinkedBlockingQueue<Message> responses)
                throws RemoteException, InterruptedException, TimeoutException, IOException;
    }

    private static Message receive(LinkedBlockingQueue<Message> responses, long seconds)
            throws InterruptedException, TimeoutException {
        Message response = responses.poll(seconds, TimeUnit.SECONDS);
        if (response == null) throw new TimeoutException();
        return response;
    }

    private static <T> T exchange(Context context, ComponentName service, Exchange<T> action) throws IOException {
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
                connected.completeExceptionally(new IOException("PixelBoard se desconectó."));
                responses.add(Message.obtain(null, ERROR, SpeechRecognizer.ERROR_SERVER_DISCONNECTED, 0));
            }
        };

        try {
            if (!context.bindService(new Intent().setComponent(service), connection, Context.BIND_AUTO_CREATE)) {
                throw new IOException("Actualiza PixelBoard y revisa que el modelo esté descargado.");
            }
        } catch (SecurityException unavailable) {
            throw new IOException("PixelBoard no permite acceder al modelo.", unavailable);
        }
        try {
            return action.run(new Messenger(connected.get(10, TimeUnit.SECONDS)), listener, responses);
        } catch (InterruptedException cancelled) {
            Thread.currentThread().interrupt();
            throw new IOException("Operación interrumpida.", cancelled);
        } catch (ExecutionException | RemoteException | TimeoutException unavailable) {
            throw new IOException("PixelBoard no respondió.", unavailable);
        } finally {
            context.unbindService(connection);
        }
    }
}
