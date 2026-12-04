import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
const workspaceDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const tools = "C:/Users/34756/.codex/plugins/cache/openai-primary-runtime/presentations/26.1123.11515/skills/presentations/container_tools";
const { finalizePresentation } = await import(pathToFileURL(path.join(tools, "artifact_tool_utils.mjs")).href);
process.env.RUNTIME_NODE_MODULES ??= await fs.realpath(path.join(workspaceDir, "build", "node_modules"));
const privateBuild = path.join(workspaceDir, "build", "asset-kit");
const finalPath = process.env.CFZ_ASSET_KIT_OUTPUT ?? path.join(workspaceDir, "output", "答辩素材包_20261125", "CFZ_答辩素材板_实测小火案例版_20261125.pptx");
await fs.mkdir(path.dirname(finalPath), { recursive: true });
const result = await finalizePresentation({
  workspaceDir,
  candidatePath: path.join(privateBuild, "素材组件_候选.pptx"),
  finalPath,
  pythonExecutable: "C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1123-915-0_26.1123.915.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe",
  integrityValidatorPath: path.join(tools, "inspect_presentation_package_integrity.py"),
  layoutValidatorPath: path.join(tools, "inspect_presentation_layout_geometry.py"),
  layoutArgs: ["--expected-slide-size-emu", "12192000,6858000", "--validate-heading-fit",
    "--require-native-table-slide", "4", "--require-native-table-slide", "7"],
  requiredNativeTableOwnerSlides: [4, 7],
  explicitTotalSlideCount: 8,
  fontPolicy: { basis: "design", families: ["Microsoft YaHei", "STZhongsong"] },
  requiredNativeChartOwnerSlides: [4, 7],
  materializeLiteralChartWorkbooks: true,
  verifyArtifactToolImport: true,
  receiptPath: process.env.CFZ_ASSET_KIT_RECEIPT ?? path.join(privateBuild, "实测小火案例版.validation.json")
});
console.log(JSON.stringify(result));









