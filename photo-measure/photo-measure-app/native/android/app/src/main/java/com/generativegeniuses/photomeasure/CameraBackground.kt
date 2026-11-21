package com.generativegeniuses.photomeasure

import android.opengl.GLES11Ext
import android.opengl.GLES20
import com.google.ar.core.Coordinates2d
import com.google.ar.core.Frame
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer

/** Minimal original OES camera renderer; all shaders are included here. */
internal class CameraBackground {
    var textureId: Int = 0; private set
    private var program = 0
    private var positionLocation = 0
    private var uvLocation = 0
    private var textureLocation = 0
    private val vertices = floats(floatArrayOf(-1f,-1f, 1f,-1f, -1f,1f, 1f,1f))
    private val uvs = floats(FloatArray(8))

    fun create() {
        val textures = IntArray(1); GLES20.glGenTextures(1, textures, 0); textureId = textures[0]
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, textureId)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        val vertex = compile(GLES20.GL_VERTEX_SHADER, "attribute vec2 aPosition; attribute vec2 aUV; varying vec2 vUV; void main(){ gl_Position=vec4(aPosition,0.0,1.0); vUV=aUV; }")
        val fragment = compile(GLES20.GL_FRAGMENT_SHADER, "#extension GL_OES_EGL_image_external : require\nprecision mediump float; uniform samplerExternalOES uTexture; varying vec2 vUV; void main(){ gl_FragColor=texture2D(uTexture,vUV); }")
        program = GLES20.glCreateProgram(); GLES20.glAttachShader(program,vertex); GLES20.glAttachShader(program,fragment); GLES20.glLinkProgram(program)
        val status = IntArray(1); GLES20.glGetProgramiv(program,GLES20.GL_LINK_STATUS,status,0)
        check(status[0] == GLES20.GL_TRUE) { "Camera renderer link failed: ${GLES20.glGetProgramInfoLog(program)}" }
        GLES20.glDeleteShader(vertex); GLES20.glDeleteShader(fragment)
        positionLocation = GLES20.glGetAttribLocation(program,"aPosition")
        uvLocation = GLES20.glGetAttribLocation(program,"aUV")
        textureLocation = GLES20.glGetUniformLocation(program,"uTexture")
    }

    fun draw(frame: Frame) {
        if (frame.timestamp == 0L) return
        vertices.position(0); uvs.position(0)
        frame.transformCoordinates2d(Coordinates2d.OPENGL_NORMALIZED_DEVICE_COORDINATES, vertices, Coordinates2d.TEXTURE_NORMALIZED, uvs)
        vertices.position(0); uvs.position(0)
        GLES20.glDisable(GLES20.GL_DEPTH_TEST); GLES20.glDepthMask(false)
        GLES20.glUseProgram(program); GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES,textureId); GLES20.glUniform1i(textureLocation,0)
        GLES20.glVertexAttribPointer(positionLocation,2,GLES20.GL_FLOAT,false,0,vertices)
        GLES20.glVertexAttribPointer(uvLocation,2,GLES20.GL_FLOAT,false,0,uvs)
        GLES20.glEnableVertexAttribArray(positionLocation); GLES20.glEnableVertexAttribArray(uvLocation)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLE_STRIP,0,4)
        GLES20.glDisableVertexAttribArray(positionLocation); GLES20.glDisableVertexAttribArray(uvLocation)
        GLES20.glDepthMask(true)
    }

    private fun compile(type: Int, source: String): Int {
        val shader = GLES20.glCreateShader(type); GLES20.glShaderSource(shader,source); GLES20.glCompileShader(shader)
        val status = IntArray(1); GLES20.glGetShaderiv(shader,GLES20.GL_COMPILE_STATUS,status,0)
        check(status[0] == GLES20.GL_TRUE) { "Camera shader failed: ${GLES20.glGetShaderInfoLog(shader)}" }
        return shader
    }
    companion object {
        private fun floats(values: FloatArray): FloatBuffer = ByteBuffer.allocateDirect(values.size*4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply { put(values); position(0) }
    }
}
