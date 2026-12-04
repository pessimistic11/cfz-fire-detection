import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const work = path.dirname(fileURLToPath(import.meta.url));
const workspaceDir = path.resolve(work, "../..");
const skill = "C:/Users/34756/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools";
const { finalizePresentation } = await import(pathToFileURL(path.join(skill,"artifact_tool_utils.mjs")).href);
process.env.RUNTIME_NODE_MODULES ??= await fs.realpath(path.join(workspaceDir, "build", "node_modules"));
const folder="./build/sync-title-font/validated";
const [index]=process.argv.slice(2).map(Number);
const version = [
  {filename:"CFZ监控火情识别_决赛答辩主线稿_20261125.pptx",slideCount:11,charts:[4,6],tables:[9]},
  {filename:"CFZ答辩预览_上篇_01-06.pptx",slideCount:6,charts:[4,6],tables:[]},
  {filename:"CFZ答辩预览_下篇_07-11.pptx",slideCount:5,charts:[],tables:[3]}
][index-1];
const finalPath=path.join(workspaceDir,folder,version.filename);
await fs.mkdir(path.dirname(finalPath),{recursive:true});
const r=await finalizePresentation({
  workspaceDir,
  candidatePath:path.join(work,`font-${index}.pptx`),
  finalPath,
  pythonExecutable:"C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe",
  integrityValidatorPath:path.join(skill,"inspect_presentation_package_integrity.py"),
  layoutValidatorPath:path.join(skill,"inspect_presentation_layout_geometry.py"),
  layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit",
    ...version.tables.flatMap(k=>["--require-native-table-slide",String(k)])],
  explicitTotalSlideCount:version.slideCount,
  fontPolicy:{basis:"design",families:["Microsoft YaHei","STZhongsong","STSong"]},
  requiredNativeTableOwnerSlides:version.tables,
  requiredNativeChartOwnerSlides:version.charts,
  verifyArtifactToolImport:true,
  receiptPath:path.join(work,`part${index}.validation.json`)
});
console.log(JSON.stringify({finalPath:r.finalPath,slides:r.packageIntegrity.slide_count,bytes:r.byteCount,
  charts:r.nativeChartValidation?.detectedOwnerSlides,warnings:r.presentationLayout.warning_count}));

