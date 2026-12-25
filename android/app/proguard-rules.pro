# QuickJS runtime & Kotlin/JS bridge
-keep class com.dokar.quickjs.** { *; }

# Keep all JNI entry classes and native method signatures intact
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class com.voidinput.android.OpenJevNative { *; }
-keep class com.voidinput.android.VoidInputLmNative { *; }

# Keep Android service/activity entry points referenced from AndroidManifest.xml
-keep class com.voidinput.android.VoidInputImeService { *; }
-keep class com.voidinput.android.MainActivity { *; }
-keep class com.voidinput.android.VoicePermissionActivity { *; }

# Strip verbose/debug/info logcat calls from Play Store release builds so no typing metadata leaks
-assumenosideeffects class android.util.Log {
    public static int v(...);
    public static int d(...);
    public static int i(...);
}
