export enum TokenType {
  STRING,
  FLAG,
}

export interface Token {
  lexeme: string;
  type: TokenType;
}

export function tokenize(inputs: string[]) {
  const tokens: Token[] = [];

  nextWord: for (const _input of inputs) {
    const input = _input.trim();
    let currentCharacterIndex = 0;

    // if it has spaces then quotes must have been used in the string somewhere
    const hasSpaces = input.includes(" ");
    const isFlag = input.startsWith("-");

    if (isFlag) {
      // detect the name of the flag
      let flag = "";

      // we're going to parse until either we hit the end of a equals
      while (currentCharacterIndex < input.length) {
        const currentCharacter = input[currentCharacterIndex++];

        if (currentCharacter === "=") break;
        else flag += currentCharacter;
      }

      tokens.push({ lexeme: flag, type: TokenType.FLAG });
    }

    if (currentCharacterIndex != input.length) {
      let lexeme = "";
      while (currentCharacterIndex < input.length) lexeme += input[currentCharacterIndex++];
      tokens.push({ lexeme, type: TokenType.STRING });
    }
  }

  return tokens;
}

type OptionType = "boolean" | "string" | "number";
type ArgumentType = "string" | "number";

// multi defaults to false and type defaults to string, optional defaults to false
type Option = {
  aliases: string[];
  description: string;
  type?: OptionType;
  multi?: boolean;
  optional?: boolean;
  min?: number;
  max?: number;
  default?: string | number | boolean;
};
type Arguments = { name: string; description: string; type?: ArgumentType; min?: number; max?: number };

interface CommandOptions {
  arguments?: Arguments;
  options?: { [key: string]: Option };
}

// prettier-ignore
type GetBaseType<T extends "boolean" | "string" | "number" | undefined> = 
  T extends "boolean" ? boolean
    : T extends "number" ? number
      : string;

// prettier-ignore
type HandleOption<T> = T extends Option 
  ? (T["multi"] extends true 
    ? GetBaseType<T["type"]>[] 
      : T["optional"] extends true ? (GetBaseType<T["type"]> | undefined) : GetBaseType<T["type"]> )
  : never;

type SubCommand<T extends CommandOptions> = {
  args: T["arguments"] extends { type: infer K } ? GetBaseType<T["arguments"]["type"]>[] : never;
  opts: { [key in keyof T["options"]]: HandleOption<T["options"][key]> };
};

export type MergeCommandOptions<Parent extends CommandOptions, Child extends CommandOptions> = {
  arguments: Parent["arguments"];
  options: Parent["options"] & Child["options"];
};

export type Parser<T extends CommandOptions> = ((args: string[]) => SubCommand<T>) & {
  extend: <I extends Pick<CommandOptions, "options">>(opts: I) => Parser<MergeCommandOptions<T, I>>;
};

export function create_command<T extends CommandOptions>(opts: T): Parser<T> {
  function getOptionByFlag(str: string) {
    const optionsConfig = opts.options;
    if (optionsConfig === undefined) return null;

    // normalize leading dashes so --flag, -flag and flag all match
    const normalized = str.replace(/^-+/, "");
    for (const key in optionsConfig) {
      const details = optionsConfig[key];
      if (details.aliases.some((alias) => alias.replace(/^-+/, "") === normalized)) return [key, details] as const;
    }

    return null;
  }

  function buildArgsOpts(parameters: Token[]): { opts: any; args: any } {
    const optionsConfig = opts.options;
    const argumentsConfig = opts.arguments;
    if (optionsConfig === undefined && argumentsConfig === undefined) return { opts: {}, args: [] };

    const rawArguments = [] as (string | number)[];
    const rawOpts = {} as any;

    let currentParameterIndex = 0;
    const hasNextParameter = () => currentParameterIndex < parameters.length;
    const getNextParameter = () => {
      if (hasNextParameter()) return parameters[currentParameterIndex++];
      else throw new Error("No next parameter");
    };

    nextParameter: while (hasNextParameter()) {
      const parameter = getNextParameter();
      if (parameter.type === TokenType.STRING) {
        if (argumentsConfig === undefined) continue nextParameter;

        const { type = "string" } = argumentsConfig;
        const value = type === "string" ? parameter.lexeme : parseFloat(parameter.lexeme);
        if (type === "number" && typeof value === "number" && isNaN(value))
          throw new Error(`Expected a number but got ${parameter.lexeme}`);
        rawArguments.push(value);
        continue nextParameter;
      }

      // Try to find a candidate for the flag, if none is found then the flag is unknown
      const optionCandidate = getOptionByFlag(parameter.lexeme);
      if (optionCandidate == null) {
        const valid_options = optionsConfig == null ? [] : Object.values(optionsConfig).flatMap((o) => o.aliases);
        throw new Error(
          `Unknown flag ${parameter.lexeme}. Valid options: ${valid_options.map((a) => "--" + a).join(", ")}`,
        );
      }

      const [optionName, optionDetails] = optionCandidate;
      if (optionDetails.type === "boolean") {
        // Support explicit values like --flag=false; a bare flag means true
        if (hasNextParameter() && parameters[currentParameterIndex].type === TokenType.STRING) {
          const value = getNextParameter().lexeme;
          if (value !== "true" && value !== "false" && value !== "0" && value !== "1")
            throw new Error(`Option ${parameter.lexeme} expected a boolean value but got ${value}`);
          rawOpts[optionName] = value === "true" || value === "1";
        } else {
          rawOpts[optionName] = true;
        }
        continue nextParameter;
      } else {
        // its either a string or number, which is the next token in the list
        if (!hasNextParameter()) throw new Error(`Option ${parameter.lexeme} requires a value`);

        const nextParameter = getNextParameter();
        if (nextParameter.type === TokenType.FLAG) throw new Error(`Option ${parameter.lexeme} requires a value`);

        // Create the value based on the tppe and if multiple can exist
        const { multi = false, type = "string" } = optionDetails;
        const value = type === "string" ? nextParameter.lexeme : parseFloat(nextParameter.lexeme);
        if (type === "number" && typeof value === "number" && isNaN(value))
          throw new Error(`Option ${parameter.lexeme} expected a number but got ${nextParameter.lexeme}`);

        if (multi === false) rawOpts[optionName] = value;
        else rawOpts[optionName] = rawOpts[optionName] ? [...(rawOpts[optionName] as string[]), value] : [value];
      }
    }

    // Validate the options and make sure that everything is filled
    if (argumentsConfig !== undefined) {
      const { min, max, type = "string" } = argumentsConfig;

      if (min && rawArguments.length < min)
        throw new Error(`Expected at least ${min} arguments but got ${rawArguments.length}`);
      if (max && rawArguments.length > max)
        throw new Error(`Expected at most ${max} arguments but got ${rawArguments.length}`);
      if (type === "number" && rawArguments.some((e) => typeof e !== "number"))
        throw new Error(`Expected all numerical arguments but got string`);
      else if (type === "string" && rawArguments.some((e) => typeof e !== "string"))
        throw new Error(`Expected all string arguments but got number`);
    }

    if (optionsConfig !== undefined) {
      for (const key in optionsConfig) {
        const {
          multi = false,
          type = "string",
          optional = false,
          aliases,
          min,
          max,
          default: defaultValue,
        } = optionsConfig[key];
        let value = rawOpts[key];
        if (value === undefined && defaultValue !== undefined) value = defaultValue;
        rawOpts[key] = value;
        const variants = aliases.join(", ");

        if (value == undefined && optional == false)
          throw new Error(`Option ${key} is required. Provide using ${variants}`);

        if (type === "number" && value !== undefined) {
          const values = Array.isArray(value) ? value : [value];
          for (const v of values) {
            if (min !== undefined && v < min)
              throw new Error(`Option ${variants} must be at least ${min} but got ${v}`);
            if (max !== undefined && v > max) throw new Error(`Option ${variants} must be at most ${max} but got ${v}`);
          }
        }
      }
    }

    return { args: rawArguments, opts: rawOpts };
  }

  function parse(_args: string[]) {
    const parameters = tokenize(_args.filter((e) => e.length > 0));
    return buildArgsOpts(parameters) as SubCommand<T>;
  }

  function extend<I extends Pick<CommandOptions, "options">>(child_opts: I): Parser<MergeCommandOptions<T, I>> {
    return create_command<MergeCommandOptions<T, I>>({
      arguments: opts.arguments,
      options: { ...(opts.options ?? {}), ...(child_opts.options ?? {}) },
    });
  }

  parse.extend = extend;
  return parse as Parser<T>;
}
