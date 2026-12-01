package com.my.first.fasedetection;

import android.Manifest;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.util.Log;
import android.view.SurfaceView;
import android.view.WindowManager;
import android.widget.TextView;
import android.widget.Toast;

import androidx.annotation.NonNull;
import androidx.appcompat.app.AppCompatActivity;
import androidx.core.app.ActivityCompat;
import androidx.core.content.ContextCompat;

import org.opencv.android.BaseLoaderCallback;
import org.opencv.android.CameraBridgeViewBase;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewFrame;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewListener2;
import org.opencv.android.LoaderCallbackInterface;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Core;
import org.opencv.core.Mat;
import org.opencv.core.MatOfRect;
import org.opencv.core.Point;
import org.opencv.core.Rect;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.imgproc.Imgproc;
import org.opencv.objdetect.CascadeClassifier;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.Random;

public class MainActivity extends AppCompatActivity implements CvCameraViewListener2 {

    private static final String TAG = "FaceDetectionApp";
    private static final int PERMISSION_REQUEST_CODE = 200;

    private CameraBridgeViewBase mOpenCvCameraView;
    private CascadeClassifier mFaceCascade;
    private TextView mStatusText;
    
    private Mat mRgba;
    private Mat mGray;

    private final String[] expressions = {"HAPPY", "SAD", "ANGRY"};
    private final Scalar[] expressionColors = {
            new Scalar(0, 255, 65, 255),   // Neon Green
            new Scalar(0, 210, 255, 255),  // Electric Blue
            new Scalar(255, 49, 49, 255)   // Fluorescent Red
    };

    private int currentIdx = 0;
    private long lastExpressionChange = 0;

    private final BaseLoaderCallback mLoaderCallback = new BaseLoaderCallback(this) {
        @Override
        public void onManagerConnected(int status) {
            if (status == LoaderCallbackInterface.SUCCESS) {
                Log.d(TAG, "OpenCV loaded successfully");
                loadCascadeFile();
                if (mOpenCvCameraView != null) {
                    mOpenCvCameraView.enableView();
                }
            } else {
                super.onManagerConnected(status);
            }
        }
    };

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setContentView(R.layout.activity_main);

        mStatusText = findViewById(R.id.status_text);
        mOpenCvCameraView = findViewById(R.id.camera_view);

        if (mOpenCvCameraView != null) {
            mOpenCvCameraView.setVisibility(SurfaceView.VISIBLE);
            mOpenCvCameraView.setCvCameraViewListener(this);
            mOpenCvCameraView.setCameraIndex(CameraBridgeViewBase.CAMERA_ID_FRONT);
            // Critical: Ensure the surface is placed on top
            mOpenCvCameraView.setZOrderMediaOverlay(true);
        }

        checkPermissions();
    }

    private void checkPermissions() {
        if (ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, new String[]{Manifest.permission.CAMERA}, PERMISSION_REQUEST_CODE);
        } else {
            initOpenCV();
        }
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, @NonNull String[] permissions, @NonNull int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == PERMISSION_REQUEST_CODE && grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
            initOpenCV();
        } else {
            Toast.makeText(this, "Camera permission required", Toast.LENGTH_LONG).show();
        }
    }

    private void initOpenCV() {
        if (!OpenCVLoader.initDebug()) {
            OpenCVLoader.initAsync(OpenCVLoader.OPENCV_VERSION, this, mLoaderCallback);
        } else {
            mLoaderCallback.onManagerConnected(LoaderCallbackInterface.SUCCESS);
        }
    }

    private void loadCascadeFile() {
        try {
            InputStream is = getResources().openRawResource(R.raw.haarcascade_frontalface_default);
            File cascadeDir = getDir("cascade", MODE_PRIVATE);
            File mCascadeFile = new File(cascadeDir, "face.xml");
            FileOutputStream os = new FileOutputStream(mCascadeFile);

            byte[] buffer = new byte[4096];
            int bytesRead;
            while ((bytesRead = is.read(buffer)) != -1) {
                os.write(buffer, 0, bytesRead);
            }
            is.close();
            os.close();

            mFaceCascade = new CascadeClassifier(mCascadeFile.getAbsolutePath());
            if (mFaceCascade.empty()) {
                Log.e(TAG, "Failed to load cascade classifier");
                mFaceCascade = null;
            } else {
                Log.d(TAG, "Loaded cascade classifier from " + mCascadeFile.getAbsolutePath());
            }
        } catch (Exception e) {
            Log.e(TAG, "Error loading cascade", e);
        }
    }

    @Override
    public void onCameraViewStarted(int width, int height) {
        Log.d(TAG, "onCameraViewStarted: " + width + "x" + height);
        mRgba = new Mat();
        mGray = new Mat();
    }

    @Override
    public void onCameraViewStopped() {
        if (mRgba != null) mRgba.release();
        if (mGray != null) mGray.release();
    }

    @Override
    public Mat onCameraFrame(CvCameraViewFrame inputFrame) {
        mRgba = inputFrame.rgba();
        mGray = inputFrame.gray();

        // Portrait Fix: OpenCV camera is landscape by default.
        // We rotate the frame 90 degrees for portrait display.
        Mat rotatedRgba = mRgba.t();
        Core.flip(rotatedRgba, rotatedRgba, 1);
        Imgproc.resize(rotatedRgba, rotatedRgba, mRgba.size());

        Mat rotatedGray = mGray.t();
        Core.flip(rotatedGray, rotatedGray, 1);
        Imgproc.resize(rotatedGray, rotatedGray, mGray.size());

        // Face Detection Logic on the rotated frame
        if (mFaceCascade != null) {
            MatOfRect faces = new MatOfRect();
            int minSize = (int) (rotatedGray.rows() * 0.2);
            mFaceCascade.detectMultiScale(rotatedGray, faces, 1.1, 2, 2, new Size(minSize, minSize), new Size());

            Rect[] facesArray = faces.toArray();
            if (facesArray.length > 0) {
                if (System.currentTimeMillis() - lastExpressionChange > 2000) {
                    currentIdx = (currentIdx + 1) % expressions.length;
                    lastExpressionChange = System.currentTimeMillis();
                }

                Scalar color = expressionColors[currentIdx];
                String text = expressions[currentIdx];

                for (Rect rect : facesArray) {
                    Imgproc.rectangle(rotatedRgba, rect.tl(), rect.br(), color, 5);
                    Imgproc.putText(rotatedRgba, text, new Point(rect.x, rect.y - 20),
                            Imgproc.FONT_HERSHEY_DUPLEX, 1.5, color, 3);
                }
                
                String status = text;
                runOnUiThread(() -> {
                    mStatusText.setText("FEELING: " + status);
                    mStatusText.setTextColor(android.graphics.Color.rgb((int)color.val[0], (int)color.val[1], (int)color.val[2]));
                });
            } else {
                runOnUiThread(() -> {
                    mStatusText.setText("SCANNING...");
                    mStatusText.setTextColor(android.graphics.Color.WHITE);
                });
            }
        }

        // Return the processed and resized-to-original-spec frame
        return rotatedRgba;
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (mOpenCvCameraView != null) mOpenCvCameraView.enableView();
    }

    @Override
    protected void onPause() {
        super.onPause();
        if (mOpenCvCameraView != null) mOpenCvCameraView.disableView();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (mOpenCvCameraView != null) mOpenCvCameraView.disableView();
    }
}
