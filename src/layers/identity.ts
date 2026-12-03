import { LayerFunction, NeuralNetwork } from "@/network";

export class IdentityLayer extends LayerFunction {
  use(nn: NeuralNetwork) {
    return nn;
  }
}
