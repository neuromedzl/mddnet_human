# /home/zlli/mddnet_human/deepexplain/tensorflow_.py
# MODIFIED FOR TENSORFLOW 2.X EAGER EXECUTION

import tensorflow as tf
import numpy as np

def _gradient(target_tensor, input_tensor):
    """
    A helper function to compute gradients in TF2.
    """
    return tf.gradients(target_tensor, input_tensor)[0]

class DeepLIFT(object):
    """
    A modernized DeepLIFT implementation for TF2 Keras models.
    """
    def __init__(self, model_or_tensors, x, reference, linear_rule='Rescale', nonlinear_rule='Rescale'):
        self.model = model_or_tensors[0].model # Get the Keras model from the input tensor
        self.x = x
        self.reference = reference
        self.linear_rule = linear_rule
        self.nonlinear_rule = nonlinear_rule
        self.target_tensor = model_or_tensors[1]

    def explain(self, layer_name):
        """
        Calculate importance scores for a specific layer.
        """
        target_layer = self.model.get_layer(layer_name)
        
        # We need to create a sub-model that outputs the activations of the target layer
        intermediate_model = tf.keras.Model(inputs=self.model.inputs, outputs=target_layer.output)
        
        # Use tf.GradientTape for automatic differentiation in eager mode
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(self.x)
            tape.watch(self.reference)
            
            x_output = intermediate_model(self.x, training=False)
            ref_output = intermediate_model(self.reference, training=False)
            
            delta_output = x_output - ref_output

            # We need the gradient of the final target with respect to the layer's output
            final_output_x = self.model(self.x, training=False)
            
        # The multiplier is the gradient of the final output w.r.t the layer's output
        # We compute this gradient for each element in the batch
        if isinstance(x_output, list):
             multipliers = tape.gradient(final_output_x, x_output)
        else:
            multipliers = [tape.gradient(final_output_x, x_output)]


        # Rescale rule: contribution = delta_input * multiplier
        # For simplicity in this adaptation, we will use a simplified form of this rule.
        # A full implementation would handle different rules (Rescale, RevealCancel, etc.)
        # Here, the 'multiplier' acts as a proxy for the importance passed down from above.
        
        total_contribs = []
        for i, delta in enumerate([delta_output]):
            contribs = delta * multipliers[i]
            total_contribs.append(contribs)
        
        del tape # Drop the tape to free resources

        return np.array(total_contribs[0]) if len(total_contribs) == 1 else [np.array(c) for c in total_contribs]

