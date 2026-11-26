package com.generativegeniuses.photomeasure

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.PointF
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import android.os.Build
import android.os.Bundle
import android.view.Gravity
import android.view.View
import android.view.WindowInsets
import android.view.WindowManager
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import com.google.ar.core.Anchor
import com.google.ar.core.ArCoreApk
import com.google.ar.core.Config
import com.google.ar.core.Frame
import com.google.ar.core.HitResult
import com.google.ar.core.Plane
import com.google.ar.core.Pose
import com.google.ar.core.Session
import com.google.ar.core.TrackingState
import org.json.JSONArray
import org.json.JSONObject
import java.time.Instant
import java.util.UUID
import java.util.concurrent.ConcurrentLinkedQueue
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.abs
import kotlin.math.asin
import kotlin.math.sqrt

/** Native camera capture. All measurement coordinates are ARCore metres, Y up. */
class ARCaptureActivity : Activity() {
    private lateinit var surface: GLSurfaceView
    private lateinit var overlay: PointOverlay
    private lateinit var instructions: TextView
    private lateinit var status: TextView
    private lateinit var add: Button
    private lateinit var undo: Button
    private lateinit var done: Button
    @Volatile private var session: Session? = null
    @Volatile private var completed = false
    @Volatile private var renderReady = false
    private var hadRunningSession = false
    private var installRequested = false
    private var permissionRequested = false
    private var resumed = false
    private var availabilityAttempts = 0
    private var pointCount = 0
    private var normalTracking = false
    private var lastTrackingText = ""
    // Explicit messages stay visible this long before live readouts replace them.
    @Volatile private var messageUntilNanos = 0L
    private lateinit var mode: String
    private val sessionId = UUID.randomUUID().toString()
    private val commands = ConcurrentLinkedQueue<String>()
    // Ceiling room mode (set on the render thread, read on the UI thread).
    @Volatile private var floorY: Float? = null
    @Volatile private var ceilingHeight: Float? = null
    @Volatile private var ceilingSource = ""
    @Volatile private var hasCeilingBase = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        mode = intent.getStringExtra("mode") ?: "distance"
        if (mode !in setOf("distance", "box", "room", "roomceiling")) { fail("invalid_mode", "Unsupported capture mode."); return }
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        val root = FrameLayout(this)
        root.setOnApplyWindowInsetsListener { view, insets ->
            if (Build.VERSION.SDK_INT >= 30) {
                val bars = insets.getInsets(WindowInsets.Type.systemBars()); view.setPadding(bars.left,bars.top,bars.right,bars.bottom)
            } else {
                @Suppress("DEPRECATION")
                view.setPadding(insets.systemWindowInsetLeft,insets.systemWindowInsetTop,insets.systemWindowInsetRight,insets.systemWindowInsetBottom)
            }
            insets
        }
        surface = GLSurfaceView(this).apply {
            preserveEGLContextOnPause = true
            setEGLContextClientVersion(2)
            setEGLConfigChooser(8,8,8,8,16,0)
            setRenderer(CaptureRenderer())
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
        root.addView(surface,FrameLayout.LayoutParams(-1,-1))
        overlay = PointOverlay(this); root.addView(overlay,FrameLayout.LayoutParams(-1,-1))
        val panel = LinearLayout(this).apply { orientation=LinearLayout.VERTICAL; setPadding(dp(12),dp(12),dp(12),dp(12)); setBackgroundColor(0xDD102C35.toInt()) }
        instructions = TextView(this).apply { setTextColor(Color.WHITE); textSize=17f }
        status = TextView(this).apply { setTextColor(Color.WHITE); textSize=15f; setPadding(0,dp(8),0,dp(8)); text="Move slowly to find real surfaces." }
        panel.addView(instructions); panel.addView(status)
        val buttons = LinearLayout(this).apply { orientation=LinearLayout.HORIZONTAL; gravity=Gravity.CENTER }
        fun button(title: String, action: () -> Unit): Button = Button(this).apply { text=title; isAllCaps=false; setOnClickListener { action() }; buttons.addView(this, LinearLayout.LayoutParams(0,dp(50),1f)) }
        button("Cancel") { fail("cancelled","Live capture was cancelled.") }
        undo = button("Undo") { commands.add("undo") }
        add = button(if(mode=="distance") "Measure" else "Add point") { commands.add("add") }
        done = button("Finish") { commands.add("finish") }.apply { visibility=if(mode=="distance") View.GONE else View.VISIBLE }
        panel.addView(buttons)
        root.addView(panel,FrameLayout.LayoutParams(-1,-2,Gravity.BOTTOM))
        setContentView(root); refreshControls()
    }

    override fun onResume() { super.onResume(); resumed=true; if (!completed && ::surface.isInitialized) startAR() }

    private fun startAR() {
        if (completed || isFinishing || isDestroyed || !resumed || hadRunningSession) return
        if (session == null) {
            try {
                val availability=ArCoreApk.getInstance().checkAvailability(this)
                if (availability.isTransient && availabilityAttempts++ < 10) {
                    status.text="Checking AR support…"
                    status.postDelayed({ if (!isFinishing && !completed) startAR() },300)
                    return
                }
                if (!availability.isSupported) { fail("ar_unavailable","AR tracking is not supported on this device. Use photo or manual measurement."); return }
                if (ArCoreApk.getInstance().requestInstall(this,!installRequested)==ArCoreApk.InstallStatus.INSTALL_REQUESTED) { installRequested=true; return }
                if (checkSelfPermission(Manifest.permission.CAMERA)!=PackageManager.PERMISSION_GRANTED) {
                    if (!permissionRequested) { permissionRequested=true; requestPermissions(arrayOf(Manifest.permission.CAMERA),40) }
                    return
                }
                val created=Session(this)
                created.configure(Config(created).apply {
                    planeFindingMode=if(mode=="room" || mode=="roomceiling") Config.PlaneFindingMode.HORIZONTAL else Config.PlaneFindingMode.HORIZONTAL_AND_VERTICAL
                    updateMode=Config.UpdateMode.LATEST_CAMERA_IMAGE
                    depthMode=Config.DepthMode.DISABLED
                })
                session=created
            } catch (error: Exception) { fail("ar_unavailable", error.message ?: "AR tracking could not start."); return }
        }
        try { session?.resume(); renderReady=true; hadRunningSession=true; surface.onResume() }
        catch (error: Exception) { fail("camera_unavailable",error.message ?: "The camera is unavailable.") }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode,permissions,grantResults)
        if(requestCode==40) {
            if(grantResults.firstOrNull()==PackageManager.PERMISSION_GRANTED) startAR()
            else fail("camera_denied","Camera permission is needed for live measurements.")
        }
    }
    override fun onPause() {
        resumed=false
        renderReady=false
        if (::surface.isInitialized) surface.onPause()
        session?.pause()
        if (hadRunningSession && !completed) fail("session_interrupted","Live capture was interrupted. Start again; coordinates cannot be mixed across sessions.")
        super.onPause()
    }
    override fun onDestroy() { session?.close(); session=null; super.onDestroy() }
    @Deprecated("Handled explicitly for the native capture activity")
    override fun onBackPressed() { fail("cancelled","Live capture was cancelled.") }

    @Synchronized private fun deliver(payload: JSONObject) {
        if(completed)return
        completed=true
        runOnUiThread { if(!isDestroyed) { setResult(RESULT_OK,Intent().putExtra("capture",payload.toString())); finish() } }
    }
    private fun fail(code: String, message: String) = deliver(JSONObject().put("error",JSONObject().put("code",code).put("message",message)))
    private fun report(message: String) { messageUntilNanos=System.nanoTime()+1_500_000_000L; runOnUiThread { if(!completed)status.text=message } }
    private fun live(message: String) { if(System.nanoTime()>=messageUntilNanos) runOnUiThread { if(!completed)status.text=message } }
    private fun refreshControls() {
        instructions.text=when(mode) {
            "distance" -> "Aim the center cross at a detected physical surface, then Measure. Range is from the camera at that instant."
            "box" -> if(pointCount<4) "Box point ${pointCount+1}/4: ${listOf(
                "put the cross where one bottom corner meets the floor or table",
                "move along one bottom edge to the next corner (width)",
                "go back to the first corner and along the other bottom edge to its corner (depth)",
                "aim at the top of any marked corner, following its line up (height)")[pointCount]}." else "Four box points captured. Finish or Undo to adjust."
            "roomceiling" -> when {
                ceilingHeight == null && !hasCeilingBase -> "Step 1: find the ceiling height. Point at the floor, then put the cross where a wall meets the floor at a clear spot and tap Add point."
                ceilingHeight == null -> "Step 2: aim straight up that wall to where it meets the ceiling, then tap Add point."
                else -> "Ceiling corners: tap each corner where two walls meet the ceiling, in order around the room ($pointCount captured). Do not repeat the first corner."
            }
            else -> "Room: add floor corners in perimeter order ($pointCount captured). Use one floor level; do not repeat the first corner."
        }
        add.isEnabled=normalTracking && (mode!="box" || pointCount<4) && pointCount<100
        undo.isEnabled=pointCount>0 || (mode=="roomceiling" && (hasCeilingBase || ceilingHeight!=null))
        done.isEnabled=normalTracking && (if(mode=="box")pointCount==4 else pointCount>=3) && (mode!="roomceiling" || ceilingHeight!=null)
    }
    private fun updateTracking(normal: Boolean, count: Int, message: String) {
        runOnUiThread {
            if(completed)return@runOnUiThread
            if(lastTrackingText!=message) { status.text=message; lastTrackingText=message }
            normalTracking=normal; pointCount=count; refreshControls()
        }
    }
    private fun vector(pose: Pose) = JSONObject().put("x",pose.tx().toDouble()).put("y",pose.ty().toDouble()).put("z",pose.tz().toDouble())
    private fun capture(poses: List<Pose>,frame: Frame): JSONObject {
        val labels=if(mode=="box")listOf("origin","width","depth","height") else poses.indices.map { if(mode=="distance")"target" else "floor-${it+1}" }
        return JSONObject().put("schemaVersion","1.0").put("sessionId",sessionId).put("coordinateSystem","right-handed-y-up")
            .put("units","m").put("tracking","normal").put("timestamp",Instant.now().toString())
            .put("points",JSONArray(poses.map { vector(it) })).put("pointLabels",JSONArray(labels))
            .put("cameraPosition",vector(frame.camera.pose)).put("source","arcore").put("mode",mode)
            .put("captureMethod","existing_plane_geometry").put("frameTimestampNanos",frame.timestamp.toString()).put("accuracyValidated",false)
    }

    private inner class CaptureRenderer : GLSurfaceView.Renderer {
        private val background=CameraBackground()
        private val anchors=ArrayList<Anchor>()
        private var ceilingBase: Anchor?=null
        private var lastLive=0L
        private var width=1; private var height=1
        private var boundSession: Session?=null
        private var lastProjection=0L
        private val projection=FloatArray(16)
        private val viewMatrix=FloatArray(16)
        private val viewProjection=FloatArray(16)
        override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
            try { background.create(); boundSession=null; GLES20.glClearColor(0f,0f,0f,1f) }
            catch(error:Exception){fail("renderer_failed",error.message ?: "Camera rendering could not start.")}
        }
        override fun onSurfaceChanged(gl: GL10?, w: Int, h: Int) { width=w.coerceAtLeast(1);height=h.coerceAtLeast(1);GLES20.glViewport(0,0,width,height) }
        private fun hit(frame: Frame): HitResult? = frame.hitTest(width/2f,height/2f).firstOrNull {
            val plane=it.trackable as? Plane
            plane!=null && plane.trackingState==TrackingState.TRACKING && plane.isPoseInPolygon(it.hitPose)
                && (mode!="room" || plane.type==Plane.Type.HORIZONTAL_UPWARD_FACING)
        }
        override fun onDrawFrame(gl: GL10?) {
            GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)
            if(completed || !renderReady)return
            val active=session ?: return
            try {
                if(boundSession!==active){active.setCameraTextureName(background.textureId);boundSession=active}
                @Suppress("DEPRECATION")
                active.setDisplayGeometry(windowManager.defaultDisplay.rotation,width,height)
                val frame=active.update()
                background.draw(frame)
                val normal=frame.camera.trackingState==TrackingState.TRACKING
                val message=if(normal)"Tracking normal. Green cross means a detected surface." else "Tracking limited: ${frame.camera.trackingFailureReason.name.lowercase().replace('_',' ')}. Move slowly and reveal texture."
                updateTracking(normal,anchors.size,message)
                var command=commands.poll()
                while(command!=null && !completed) {
                    when(command) {
                        "undo" -> if(anchors.isNotEmpty()){anchors.removeAt(anchors.lastIndex).detach();report("Last point removed.")}
                            else if(mode=="roomceiling" && ceilingHeight!=null){ceilingHeight=null;if(ceilingSource=="arcore-ceiling-plane")floorY=null;report("Ceiling height cleared.")}
                            else if(mode=="roomceiling" && ceilingBase!=null){ceilingBase?.detach();ceilingBase=null;hasCeilingBase=false;floorY=null;report("Wall base removed.")}
                        "add" -> {
                            if(!normal)report("Wait for normal tracking before adding a point.")
                            else if(mode=="roomceiling")addCeiling(frame)
                            else if(mode=="box")addBox(frame)
                            else if((mode!="box" || anchors.size<4) && anchors.size<100) {
                                val result=hit(frame)
                                if(result==null)report("No detected surface at the cross. Move the phone and try again.")
                                else {
                                    val pose=result.hitPose
                                    if(anchors.any { distance(it.pose,pose)<0.005 })report("That point is too close to an existing point.")
                                    else if(mode=="room" && !level(anchors.map { it.pose }+pose))report("Choose one floor level. The captured height span must stay within 2 cm.")
                                    else if(mode=="distance")deliver(capture(listOf(pose),frame))
                                    else {anchors.add(result.createAnchor());report("Point ${anchors.size} captured on a detected plane.")}
                                }
                            }
                        }
                        "finish" -> {
                            val enough=if(mode=="box")anchors.size==4 else anchors.size>=3
                            if(!normal || anchors.any { it.trackingState!=TrackingState.TRACKING })report("Wait until tracking and every point anchor are stable.")
                            else if(mode=="room" && !level(anchors.map { it.pose }))report("Refined floor anchors differ by more than 2 cm. Undo and recapture the affected corners.")
                            else if(mode=="roomceiling") {
                                val f=floorY; val h=ceilingHeight
                                if(f!=null && h!=null && anchors.size>=3) {
                                    // Ceiling corners straight down to floor level give the floor plan.
                                    val floorPoses=anchors.map { Pose.makeTranslation(it.pose.tx(),f,it.pose.tz()) }
                                    deliver(capture(floorPoses,frame).put("mode","room").put("captureMethod","ceiling_plane_intersection")
                                        .put("ceilingHeightM",h.toDouble()).put("ceilingHeightSource",ceilingSource)
                                        .put("pointLabels",JSONArray(floorPoses.indices.map { "ceiling-corner-${it+1}" })))
                                }
                            }
                            else if(enough)deliver(capture(anchors.map { it.pose },frame))
                        }
                    }
                    command=commands.poll()
                }
                if(completed)return
                if(normal && mode=="roomceiling" && ceilingHeight==null && ceilingBase!=null && frame.timestamp-lastLive>100_000_000L) {
                    lastLive=frame.timestamp
                    val c=ceilingCandidate(frame)
                    live(if(c!=null)"Ceiling height ${"%.1f".format(c/0.0254f)} in. Tap Add point to keep it." else "Aim straight up from the marked spot to where the wall meets the ceiling.")
                }
                if(normal && mode=="box" && anchors.size==3 && frame.timestamp-lastLive>100_000_000L) {
                    lastLive=frame.timestamp
                    val c=heightCandidate(frame)
                    live(if(c!=null)"Height ${"%.1f".format(c.first/0.0254f)} in, above corner ${c.second}. Tap Add point to keep it." else "Aim at the top of one of the marked corners: follow its line straight up.")
                }
                if(frame.timestamp-lastProjection>33_000_000L) {
                    lastProjection=frame.timestamp
                    frame.camera.getProjectionMatrix(projection,0,0.01f,1000f)
                    frame.camera.getViewMatrix(viewMatrix,0)
                    Matrix.multiplyMM(viewProjection,0,projection,0,viewMatrix,0)
                    val points=anchors.mapIndexedNotNull { index,anchor ->
                        if(anchor.trackingState!=TrackingState.TRACKING)return@mapIndexedNotNull null
                        val p=anchor.pose;val clip=FloatArray(4)
                        Matrix.multiplyMV(clip,0,viewProjection,0,floatArrayOf(p.tx(),p.ty(),p.tz(),1f),0)
                        if(clip[3]<=0f)null else Pair(index+1,PointF((clip[0]/clip[3]+1)*width/2,(1-clip[1]/clip[3])*height/2))
                    }
                    val hasSurface=normal && (if(mode=="box") (if(anchors.size<3) boxFloorHit(frame)!=null else heightCandidate(frame)!=null) else hit(frame)!=null)
                    // Box height: thin vertical guides above the three bottom corners.
                    val guides=if(mode=="box" && anchors.size==3) anchors.mapNotNull { a ->
                        val p=a.pose
                        fun screen(y:Float):PointF? {val clip=FloatArray(4);Matrix.multiplyMV(clip,0,viewProjection,0,floatArrayOf(p.tx(),y,p.tz(),1f),0)
                            return if(clip[3]<=0f)null else PointF((clip[0]/clip[3]+1)*width/2,(1-clip[1]/clip[3])*height/2)}
                        val bottom=screen(p.ty()); val top=screen(p.ty()+1.5f)
                        if(bottom!=null && top!=null)Pair(bottom,top) else null
                    } else emptyList()
                    overlay.post { overlay.points=points;overlay.guides=guides;overlay.hasSurface=hasSurface;overlay.invalidate() }
                }
            } catch(error:Exception){fail("ar_failed",error.message ?: "AR capture failed. Start a new session.")}
        }
        /**
         * Box corners without needing the box's own faces to be detected: the three bottom corners
         * lie on the floor or table plane the box stands on (a large surface ARCore finds quickly),
         * and the height is measured straight up a marked corner to where the cross ray passes closest.
         */
        private fun addBox(frame: Frame) {
            val active=session ?: return
            if(anchors.size<3) {
                val p=boxFloorHit(frame) ?: run { report("Point at the floor or table the box stands on until the phone finds it, then aim at the corner where the box meets it."); return }
                val first=anchors.firstOrNull()?.pose
                if(first!=null && abs(p.ty()-first.ty())>0.03f){report("That point is not on the same surface as the first corner. Aim where the box meets the floor or table.");return}
                if(anchors.any { distance(it.pose,p)<0.02 }){report("That corner is too close to one you already marked.");return}
                // All bottom corners share the first corner's height, so the edges stay level and square to the height edge.
                val level=if(first!=null)Pose.makeTranslation(p.tx(),first.ty(),p.tz()) else p
                anchors.add(active.createAnchor(level)); report("Corner ${anchors.size} placed.")
            } else if(anchors.size==3) {
                val c=heightCandidate(frame) ?: run { report("Aim at the top of one of the marked corners: follow its line straight up."); return }
                // The capture format puts the height point above the first corner; the height is the same whichever corner's line was used.
                val base=anchors[0].pose
                anchors.add(active.createAnchor(Pose.makeTranslation(base.tx(),base.ty()+c.first,base.tz())))
                report("Height ${"%.1f".format(c.first/0.0254f)} in. Finish, or Undo to aim again.")
            }
        }
        /**
         * Where the cross meets the surface the box stands on: an upward plane at least 5 cm below the
         * camera. A direct hit wins; otherwise the plane is extended past its detected area (corners are
         * often hidden by the box edge): the first corner's plane once one is marked, else the nearest plane.
         */
        private fun boxFloorHit(frame: Frame): Pose? {
            val camY=frame.camera.pose.ty()
            frame.hitTest(width/2f,height/2f).firstOrNull {
                val plane=it.trackable as? Plane
                plane!=null && plane.trackingState==TrackingState.TRACKING && plane.type==Plane.Type.HORIZONTAL_UPWARD_FACING && it.hitPose.ty()<camY-0.05f
                    && (anchors.isEmpty() || abs(it.hitPose.ty()-anchors[0].pose.ty())<=0.03f)
            }?.let { return Pose.makeTranslation(it.hitPose.tx(),it.hitPose.ty(),it.hitPose.tz()) }
            val (o,d)=centreRay(frame)
            if(d[1]>=-0.02f)return null
            fun at(y:Float):FloatArray? { val t=(y-o[1])/d[1]; return if(t<=0f || t>=20f) null else floatArrayOf(o[0]+t*d[0],y,o[2]+t*d[2]) }
            // No direct hit. After the first corner: extend that corner's surface.
            anchors.firstOrNull()?.pose?.ty()?.let { y -> return at(y)?.let { Pose.makeTranslation(it[0],it[1],it[2]) } }
            // First corner: the upward plane whose detected area the cross lands nearest (within 50 cm), so a corner
            // just past a table's detected edge lands on the table, and one beside the floor's lands on the floor.
            var best:Pair<FloatArray,Float>?=null
            session?.getAllTrackables(Plane::class.java)?.forEach { plane ->
                if(plane.trackingState!=TrackingState.TRACKING || plane.type!=Plane.Type.HORIZONTAL_UPWARD_FACING || plane.centerPose.ty()>=camY-0.05f)return@forEach
                val p=at(plane.centerPose.ty()) ?: return@forEach
                val c=plane.centerPose
                val outside=maxOf(0f,sqrt((p[0]-c.tx())*(p[0]-c.tx())+(p[2]-c.tz())*(p[2]-c.tz()))-maxOf(plane.extentX,plane.extentZ)/2)
                if(outside<=0.5f && (best==null || outside<best!!.second))best=Pair(p,outside)
            }
            return best?.first?.let { Pose.makeTranslation(it[0],it[1],it[2]) }
        }
        /**
         * Height from the cross: for each marked bottom corner, the point on its vertical line closest to
         * the cross ray. Use the corner whose line the ray passes nearest, and only if it passes close.
         * Returns the height and the corner number (1-3).
         */
        private fun heightCandidate(frame: Frame): Pair<Float,Int>? {
            if(mode!="box" || anchors.size!=3)return null
            val (o,d)=centreRay(frame)
            var best: Triple<Float,Int,Float>?=null
            anchors.forEachIndexed { i,a ->
                val base=a.pose
                val w=floatArrayOf(base.tx()-o[0],base.ty()-o[1],base.tz()-o[2])
                val b=d[1]; val dd=w[1]; val e=d[0]*w[0]+d[1]*w[1]+d[2]*w[2]; val den=1-b*b
                if(den<=1e-6f)return@forEachIndexed
                val h=(b*e-dd)/den; val t=(e-b*dd)/den
                if(h<=0.02f || t<=0f)return@forEachIndexed
                val mx=base.tx()-(o[0]+t*d[0]); val my=base.ty()+h-(o[1]+t*d[1]); val mz=base.tz()-(o[2]+t*d[2])
                val miss=sqrt(mx*mx+my*my+mz*mz)
                if(miss>maxOf(0.04f,0.05f*t))return@forEachIndexed
                if(best==null || miss<best!!.third)best=Triple(h,i+1,miss)
            }
            return best?.let { Pair(it.first,it.second) }
        }
        /** Ray through the screen centre: camera position and its forward axis. */
        private fun centreRay(frame: Frame): Pair<FloatArray, FloatArray> {
            val pose=frame.camera.displayOrientedPose
            val z=pose.zAxis
            val d=floatArrayOf(-z[0],-z[1],-z[2]); val n=sqrt((d[0]*d[0]+d[1]*d[1]+d[2]*d[2]).toDouble()).toFloat()
            return Pair(floatArrayOf(pose.tx(),pose.ty(),pose.tz()), floatArrayOf(d[0]/n,d[1]/n,d[2]/n))
        }
        /** The floor under the cross: an upward horizontal plane well below the camera (not limited to its polygon). */
        private fun floorHit(frame: Frame): Pose? = frame.hitTest(width/2f,height/2f).firstOrNull {
            val plane=it.trackable as? Plane
            plane!=null && plane.trackingState==TrackingState.TRACKING && plane.type==Plane.Type.HORIZONTAL_UPWARD_FACING
                && it.hitPose.ty() < frame.camera.pose.ty()-0.25f
        }?.hitPose
        /** Ceiling height from the wall-base point: closest approach of the cross ray to the vertical through it. */
        private fun ceilingCandidate(frame: Frame): Float? {
            val base=ceilingBase?.pose ?: return null
            val (o,d)=centreRay(frame)
            val w=floatArrayOf(base.tx()-o[0],base.ty()-o[1],base.tz()-o[2])
            val b=d[1]; val dd=w[1]; val e=d[0]*w[0]+d[1]*w[1]+d[2]*w[2]; val den=1-b*b
            if(den<1e-6f)return null
            val h=(b*e-dd)/den; val t=(e-b*dd)/den
            if(t<=0f || h<=1.5f || h>=6f)return null
            val miss=sqrt(((base.tx()-(o[0]+t*d[0])).let{it*it}+(base.ty()+h-(o[1]+t*d[1])).let{it*it}+(base.tz()-(o[2]+t*d[2])).let{it*it}).toDouble()).toFloat()
            return if(miss<=maxOf(0.05f,0.05f*t))h else null
        }
        /** A ceiling plane ARCore found (downward-facing, above the camera), as a height above the floor. */
        private fun detectedCeiling(frame: Frame): Float? {
            val f=floorY ?: return null
            return session?.getAllTrackables(Plane::class.java)?.filter { it.trackingState==TrackingState.TRACKING && it.type==Plane.Type.HORIZONTAL_DOWNWARD_FACING && it.centerPose.ty()>frame.camera.pose.ty()+0.2f }
                ?.map { it.centerPose.ty()-f }?.filter { it>1.5f && it<6f }?.maxOrNull()
        }
        private fun addCeiling(frame: Frame) {
            val active=session ?: return
            val h=ceilingHeight
            if(h==null) {
                if(ceilingBase==null) {
                    val hit=floorHit(frame) ?: run { report("Point at the floor until the phone finds it, then aim where a wall meets the floor."); return }
                    floorY=hit.ty()
                    val found=detectedCeiling(frame)
                    if(found!=null){ceilingHeight=found;ceilingSource="arcore-ceiling-plane";report("The phone found the ceiling: ${"%.1f".format(found/0.0254f)} in up. Now tap the ceiling corners.");return}
                    ceilingBase=active.createAnchor(hit); hasCeilingBase=true
                    report("Wall base marked. Now aim straight up the wall to the ceiling.")
                } else {
                    val c=ceilingCandidate(frame) ?: run { report("Aim straight up from the marked spot to where the wall meets the ceiling."); return }
                    ceilingHeight=c; ceilingSource="vertical-from-wall-base"
                    report("Ceiling height ${"%.1f".format(c/0.0254f)} in. Now tap the ceiling corners in order.")
                }
                return
            }
            val f=floorY ?: return
            val (o,d)=centreRay(frame)
            if(Math.toDegrees(asin(d[1].toDouble().coerceIn(-1.0,1.0)))<=8.0){report("Tilt the phone up more at that corner, or step back from it.");return}
            val t=(f+h-o[1])/d[1]
            if(t<=0f || t>=20f){report("That corner is too far away. Move closer.");return}
            val p=Pose.makeTranslation(o[0]+t*d[0],o[1]+t*d[1],o[2]+t*d[2])
            if(anchors.any { distance(it.pose,p)<0.05 }){report("That corner is too close to an existing one.");return}
            anchors.add(active.createAnchor(p)); report("Ceiling corner ${anchors.size} placed.")
        }
        private fun distance(a:Pose,b:Pose):Double {val x=(a.tx()-b.tx()).toDouble();val y=(a.ty()-b.ty()).toDouble();val z=(a.tz()-b.tz()).toDouble();return sqrt(x*x+y*y+z*z)}
        private fun level(poses:List<Pose>):Boolean = poses.isEmpty() || poses.maxOf { it.ty() }-poses.minOf { it.ty() } <= 0.02f
    }

    private class PointOverlay(activity:Activity):View(activity) {
        var points:List<Pair<Int,PointF>> = emptyList()
        var hasSurface=false
        var guides:List<Pair<PointF,PointF>> = emptyList()
        private val paint=Paint(Paint.ANTI_ALIAS_FLAG)
        override fun onDraw(canvas:Canvas) {
            super.onDraw(canvas)
            val d=resources.displayMetrics.density
            paint.color=if(hasSurface)Color.rgb(100,240,180) else Color.WHITE
            paint.strokeWidth=2*d
            canvas.drawLine(width/2f-13*d,height/2f,width/2f+13*d,height/2f,paint)
            canvas.drawLine(width/2f,height/2f-13*d,width/2f,height/2f+13*d,paint)
            paint.color=Color.argb(204,100,240,180);paint.strokeWidth=1.5f*d
            for((bottom,top)in guides)canvas.drawLine(bottom.x,bottom.y,top.x,top.y,paint)
            for((index,p)in points){paint.color=Color.rgb(100,240,180);canvas.drawCircle(p.x,p.y,7*d,paint);paint.color=Color.WHITE;paint.textSize=18*resources.displayMetrics.scaledDensity;paint.setShadowLayer(2*d,0f,0f,Color.BLACK);canvas.drawText(index.toString(),p.x+10*d,p.y-10*d,paint);paint.clearShadowLayer()}
        }
    }
    private fun dp(value:Int)=(value*resources.displayMetrics.density).toInt()
}
