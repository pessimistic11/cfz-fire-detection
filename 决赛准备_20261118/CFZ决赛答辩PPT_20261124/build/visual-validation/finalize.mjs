import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const work = path.dirname(fileURLToPath(import.meta.url));
const workspaceDir = path.resolve(work, "../..");
const skill = "C:/Users/34756/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools";
const { finalizePresentation } = await import(pathToFileURL(path.join(skill,"artifact_tool_utils.mjs")).href);
process.env.RUNTIME_NODE_MODULES ??= await fs.realpath(path.join(workspaceDir, "build", "node_modules"));
const finalPath = path.join(work, "validated", "CFZ监控火情识别_决赛答辩主线稿_20261125.pptx");
await fs.mkdir(path.dirname(finalPath), { recursive: true });
const r = await finalizePresentation({
  workspaceDir,
  candidatePath: path.join(work, "updated-candidate.pptx"),
  finalPath,
  pythonExecutable: "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe",
  integrityValidatorPath: path.join(skill, "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(skill, "inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu","12192000,6858000","--validate-heading-fit",
    "--require-native-table-slide","9"],
  explicitTotalSlideCount: 11,
  fontPolicy: { basis: "design", families: ["Microsoft YaHei","STZhongsong","STSong"] },
  requiredNativeTableOwnerSlides: [9],
  requiredNativeChartOwnerSlides: [4, 6],
  materializeLiteralChartWorkbooks: true,
  verifyArtifactToolImport: true,
  receiptPath: path.join(work, "opening.validation.json")
});
console.log(JSON.stringify({slides:r.packageIntegrity.slide_count, warnings:r.presentationLayout.warning_count, chartSlides:r.nativeChartValidation.detectedOwnerSlides, imported:r.firstPartyImport.passed}));

