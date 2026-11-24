import { load_glove, load_word2vec } from "@scinorandex/embeddings";
import path from "path";

const glove_path = path.join(process.cwd(), "./embeddings/glove.840B.300d.txt");
const w2v_path = path.join(process.cwd(), "./embeddings/word2vec-300d-GoogleNews.bin.gz");

export async function load_embeddings(model: "word2vec" | "glove") {
  if (model === "word2vec") return load_word2vec(w2v_path, { cache: true });
  if (model === "glove") return load_glove(glove_path, { cache: true });
  throw new Error("Unknown model: " + model);
}
