import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const work=path.dirname(fileURLToPath(import.meta.url));
const workspaceDir=path.resolve(work,"../..");
const skill="C:/Users/34756/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools";
const { finalizePresentation }=await import(pathToFileURL(path.join(skill,"artifact_tool_utils.mjs")).href);
process.env.RUNTIME_NODE_MODULES ??= await fs.realpath(path.join(workspaceDir,"build","node_modules"));
const index=Number(process.argv[2]);
const versions=[
    {source:"subtitles-1.pptx",name:"CFZ监控火情识别_决赛答辩主线稿_20261125.pptx",slides:11,charts:[4,6,9],tables:[9]},
    {source:"subtitles-2.pptx",name:"CFZ答辩预览_上篇_01-06.pptx",slides:6,charts:[4,6],tables:[]},
    {source:"subtitles-3.pptx",name:"CFZ答辩预览_下篇_07-11.pptx",slides:5,charts:[3],tables:[3]}
];
const v=versions[index-1];
const finalPath=path.join(work,"validated",v.name);
await fs.mkdir(path.dirname(finalPath),{recursive:true});
const report=await finalizePresentation({
    workspaceDir,candidatePath:path.join(work,v.source),finalPath,
    pythonExecutable:"C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe",
    integrityValidatorPath:path.join(skill,"inspect_presentation_package_integrity.py"),
    layoutValidatorPath:path.join(skill,"inspect_presentation_layout_geometry.py"),
    layoutArgs:["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit",
      ...v.tables.flatMap(n=>["--require-native-table-slide",String(n)])],
    explicitTotalSlideCount:v.slides,requiredNativeChartOwnerSlides:v.charts,
    requiredEmbeddedWorkbookChartOwnerSlides:index===1?[]:v.charts,requiredNativeTableOwnerSlides:v.tables,
    fontPolicy:{basis:"design",families:["Microsoft YaHei","STZhongsong","STSong"]},
    materializeLiteralChartWorkbooks:false,verifyArtifactToolImport:true,
    receiptPath:path.join(work,"rev2-part-"+index+".validation.json")
});
console.log(JSON.stringify({file:v.name,slides:report.packageIntegrity.slide_count,bytes:report.byteCount,
  charts:report.nativeChartValidation.detectedOwnerSlides,warnings:report.presentationLayout.warning_count}));