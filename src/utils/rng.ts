export const create_seed = (initial: number) => {
  return { get: () => initial++ };
};

export type Seed = ReturnType<typeof create_seed>;

export function mulberry32(seed: Seed): () => number {
  let a = seed.get() >>> 0;

  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
