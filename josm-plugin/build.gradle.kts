plugins {
  java
  id("org.openstreetmap.josm") version "0.8.2"
}

repositories {
  mavenCentral()
}

dependencies {
  // Java has no WebP reader. BSD-3-Clause, packed into the plugin's jar (docs/licenses).
  packIntoJar("com.twelvemonkeys.imageio:imageio-webp:3.15.3")

  testImplementation(platform("org.junit:junit-bom:5.13.4"))
  testImplementation("org.junit.jupiter:junit-jupiter")
  testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

josm {
  pluginName = "pmtiles-imagery"
  // The oldest JOSM the plugin is built for and tested with
  josmCompileVersion = "19613"
  manifest {
    description = "Shows raster PMTiles archives (WebP, PNG, JPEG) as an imagery layer, from an https address or a local file."
    mainClass = "org.openstreetmap.josm.plugins.pmtilesimagery.PmtilesImageryPlugin"
    minJosmVersion = "19613"
    author = "The authors of quasi-aerial-imagery"
    canLoadAtRuntime = true
    iconPath = "images/pmtiles-imagery.svg"
    minJavaVersion = 17
  }
}

tasks.withType<JavaCompile>().configureEach {
  options.release.set(17)
  options.encoding = "UTF-8"
  options.compilerArgs.addAll(listOf("-Xlint:all,-serial,-processing", "-Werror"))
}

// The license of the packed library, and ours
tasks.jar {
  from("LICENSE")
  from("docs/licenses") { into("licenses") }
}

tasks.test {
  useJUnitPlatform()
  systemProperty("java.awt.headless", "true")
}

// People download the jar from the repository, so the built one lies next to the README
tasks.build {
  val built = layout.buildDirectory.file("dist/pmtiles-imagery.jar")
  val target = layout.projectDirectory.file("pmtiles-imagery.jar")
  doLast { built.get().asFile.copyTo(target.asFile, overwrite = true) }
}
