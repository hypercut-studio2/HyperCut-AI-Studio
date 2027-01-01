$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot)
$sdk = if ($env:ANDROID_HOME) { $env:ANDROID_HOME } else { Join-Path $env:USERPROFILE 'AppData\Local\Android\Sdk' }
$tools = Join-Path $sdk 'build-tools\35.0.0'
$lib = Join-Path $sdk 'platforms\android-35\android.jar'
$dir = Join-Path $PWD 'build\android'
$apk = 'build\android\HyperCut-Android-new.apk'  # Never overwrite a released APK
New-Item -ItemType Directory -Force "$dir\classes","$dir\dex" | Out-Null
function Invoke-AndroidBuildStep {
    $program=$args[0]
    $arguments=$args[1..($args.Length-1)]
    & $program @arguments
    if ($LASTEXITCODE) { throw "$program failed" }
}
Invoke-AndroidBuildStep "$tools\aapt2.exe" link -I $lib --manifest mobile/AndroidManifest.xml -o "$dir\unsigned.apk"
Invoke-AndroidBuildStep javac -encoding UTF-8 -source 8 -target 8 -classpath $lib -d "$dir\classes" mobile/Editor.java
Invoke-AndroidBuildStep jar cf "$dir\classes.jar" -C "$dir\classes" .
Invoke-AndroidBuildStep "$tools\d8.bat" --lib $lib --min-api 29 --output "$dir\dex" "$dir\classes.jar"
Invoke-AndroidBuildStep jar uf "$dir\unsigned.apk" -C "$dir\dex" classes.dex
Invoke-AndroidBuildStep "$tools\zipalign.exe" -f 4 "$dir\unsigned.apk" "$dir\aligned.apk"
if (!(Test-Path "$dir\debug.jks")) {
    Invoke-AndroidBuildStep keytool -genkeypair -keystore "$dir\debug.jks" -storepass android -keypass android -alias hypercutdev -keyalg RSA -keysize 2048 -validity 10000 -dname 'CN=HyperCut Development'
}
Invoke-AndroidBuildStep "$tools\apksigner.bat" sign --ks "$dir\debug.jks" --ks-pass pass:android --out $apk "$dir\aligned.apk"
Invoke-AndroidBuildStep "$tools\apksigner.bat" verify --verbose $apk
