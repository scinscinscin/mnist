export function porter_stemmer(word: string) {
  if (word.length <= 2) return word.toLowerCase();

  let str = word.toLowerCase();

  // Step 1a
  str = str
    .replace(/sses$/, "ss")
    .replace(/ies$/, "i")
    .replace(/(.)(s)$/, "$1");

  // Step 1b
  if (str.match(/(eed|ing|ed)$/)) {
    const suffix = str.match(/(eed|ing|ed)$/)![0];
    const stem = str.slice(0, -suffix.length);

    if (count_vowel_consonant_seq(stem) > 0) {
      if (suffix === "eed") {
        str = stem + "ee";
      } else {
        str = stem;
        if (
          str.match(/(at|bl|iz)$/) ||
          (is_double_consonant(str) && !["l", "s", "z"].includes(str[str.length - 1])) ||
          (count_vowel_consonant_seq(str) === 0 && has_vowel_suffix(str))
        ) {
          str += "e";
        }
      }
    }
  }

  // Step 1c
  if (str.endsWith("y") && count_vowel_consonant_seq(str.slice(0, -1)) > 0) {
    str = str.slice(0, -1) + "i";
  }

  // Step 2
  const step2_rules = [
    ["ational", "ate"],
    ["tional", "tion"],
    ["enci", "ence"],
    ["anci", "ance"],
    ["izer", "ize"],
    ["isation", "ize"],
    ["ation", "ate"],
    ["ator", "ate"],
    ["alism", "al"],
    ["iveness", "ive"],
    ["fulness", "ful"],
    ["ousli", "ous"],
    ["ization", "ize"],
    ["ative", "ate"],
    ["aliti", "al"],
    ["iviti", "ive"],
    ["biliti", "ble"],
  ];

  for (const [pattern, replacement] of step2_rules) {
    if (str.endsWith(pattern) && count_vowel_consonant_seq(str.slice(0, -pattern.length)) > 0) {
      str = str.slice(0, -pattern.length) + replacement;
      break;
    }
  }

  // Step 3
  const step3_rules = [
    ["icate", "ic"],
    ["ative", ""],
    ["alize", "al"],
    ["iciti", "ic"],
    ["ical", "ic"],
    ["ful", ""],
    ["ness", ""],
  ];

  for (const [pattern, replacement] of step3_rules) {
    if (str.endsWith(pattern) && count_vowel_consonant_seq(str.slice(0, -pattern.length)) > 0) {
      str = str.slice(0, -pattern.length) + replacement;
      break;
    }
  }

  // Step 4
  const step4_patterns = [
    "al",
    "ance",
    "ence",
    "er",
    "ic",
    "able",
    "ible",
    "ant",
    "ement",
    "ment",
    "ent",
    "ion",
    "ou",
    "ism",
    "ate",
    "iti",
    "ous",
    "ive",
    "ize",
  ];

  for (const pattern of step4_patterns) {
    if (str.endsWith(pattern) && count_vowel_consonant_seq(str.slice(0, -pattern.length)) > 1) {
      if (pattern === "ion" && str.slice(-4, -1).match(/[st]/)) {
        str = str.slice(0, -3);
      } else {
        str = str.slice(0, -pattern.length);
      }
      break;
    }
  }

  // Step 5a
  if (str.endsWith("e")) {
    const stem = str.slice(0, -1);
    if (count_vowel_consonant_seq(stem) > 1 || (count_vowel_consonant_seq(stem) === 1 && !has_cvc(stem))) {
      str = stem;
    }
  }

  // Step 5b
  if (
    str.length > 1 &&
    is_double_consonant(str) &&
    str.endsWith("l") &&
    count_vowel_consonant_seq(str.slice(0, -1)) > 1
  ) {
    str = str.slice(0, -1);
  }

  return str;
}

function count_vowel_consonant_seq(str: string) {
  let m = 0;
  let i = 0;

  while (i < str.length) {
    if (is_vowel(str[i])) {
      i++;
      while (i < str.length && !is_vowel(str[i])) i++;
      m++;
    } else {
      i++;
    }
  }

  return m;
}

function is_vowel(char: string) {
  return ["a", "e", "i", "o", "u"].includes(char);
}

function is_double_consonant(str: string) {
  if (str.length < 2) return false;
  const last = str[str.length - 1];
  return str[str.length - 2] === last && !is_vowel(last);
}

function has_cvc(str: string) {
  if (str.length < 3) return false;
  const len = str.length;
  return !is_vowel(str[len - 3]) && is_vowel(str[len - 2]) && !is_vowel(str[len - 1]);
}

function has_vowel_suffix(str: string) {
  if (str.length < 2) return false;
  return is_vowel(str[str.length - 2]) && !is_vowel(str[str.length - 1]);
}
