import { Layer, LayerFunction, NeuralNetwork } from "../network";

export class IdentityLayer extends LayerFunction {
  use(nn: NeuralNetwork) {
    return nn;
  }
}

export class RepeaterLayer extends LayerFunction {
  constructor(
    public readonly generator: (() => Layer | LayerFunction)[],
    public readonly repeat_n: number,
  ) {
    super();
  }

  use(nn: NeuralNetwork) {
    let ret = nn;
    for (let i = 0; i < this.repeat_n; i++)
      for (let layer_generator of this.generator) ret = ret.add_layer(layer_generator());
    return ret;
  }
}
