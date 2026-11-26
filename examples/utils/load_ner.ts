import fs from "fs";
import path from "path";

export type Sample = {
  words: string[];
  pos_tags: string[];
  chunk_tags: string[];
  ner_tags: string[];
};

// Parses a CoNLL-2003 style dataset: each line holds one token in the columns
// "word pos_tag chunk_tag ner_tag", sentences are separated by blank lines,
// and documents by "-DOCSTART-" lines.
export function load_ner(p = "./datasets/ner/eng.testa"): Sample[] {
  const str = fs.readFileSync(path.join(process.cwd(), p), { encoding: "utf-8" });

  const samples = [] as Sample[];
  let words = [] as string[];
  let pos_tags = [] as string[];
  let chunk_tags = [] as string[];
  let ner_tags = [] as string[];

  const flush = () => {
    if (words.length == 0) return;
    samples.push({ words, pos_tags, chunk_tags, ner_tags });
    words = [];
    pos_tags = [];
    chunk_tags = [];
    ner_tags = [];
  };

  for (const line of str.split(/\r?\n/)) {
    if (!line.trim()) {
      // A blank line marks the end of the current sentence
      flush();
      continue;
    }

    const parts = line.split(" ");
    if (parts.length !== 4) throw new Error(`Expected 4 columns (word, pos, chunk, ner) per line, got: ${line}`);

    const [word, pos, chunk, ner] = parts;
    if (word === "-DOCSTART-") continue;

    words.push(word);
    pos_tags.push(pos);
    chunk_tags.push(chunk);
    ner_tags.push(ner);
  }

  // The file may not end with a blank line, so flush the last sentence
  flush();
  return samples;
}

console.log(load_ner()[3]);
