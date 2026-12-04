import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { FileBlob, PresentationFile } from "@oai/artifact-tool";
const work = path.dirname(fileURLToPath(import.meta.url));
const p = await PresentationFile.importPptx(await FileBlob.load(path.join(work, "candidate-1.pptx")));
for (const i of [1, 2]) {
  const result = await p.slides.getItem(i-1).export({format:"png",scale:1});
  await fs.writeFile(path.join(work,"qa","tool-"+i+".png"),new Uint8Array(await result.arrayBuffer()));
}