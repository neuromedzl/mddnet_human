import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Layer
from tensorflow.keras import activations, initializers, regularizers, constraints
import numpy as np

class SparseTF(Layer):
    def __init__(self, units, map=None, nonzero_ind=None, kernel_initializer='glorot_uniform', W_regularizer=None,
                 activation='tanh', use_bias=True,
                 bias_initializer='zeros', bias_regularizer=None, kernel_constraint=None, bias_constraint=None,
                 **kwargs):
        super(SparseTF, self).__init__(**kwargs)
        self.units = units
        self.activation = activation
        self.map = map
        self.nonzero_ind = nonzero_ind
        self.use_bias = use_bias
        self.kernel_initializer = initializers.get(kernel_initializer)
        self.kernel_regularizer = regularizers.get(W_regularizer)
        self.bias_initializer = initializers.get(bias_initializer)
        self.bias_regularizer = regularizers.get(bias_regularizer)
        self.activation_fn = activations.get(activation)
        self.kernel_constraint = constraints.get(kernel_constraint)
        self.bias_constraint = bias_constraint

    def build(self, input_shape):
        input_dim = input_shape[-1]
        
        # --- THE CRITICAL FIX ---
        # When loading a model, Keras deserializes numpy arrays as 'ListWrapper' objects.
        # We must convert it back to a numpy array before using it.
        if self.nonzero_ind is not None and not isinstance(self.nonzero_ind, np.ndarray):
            self.nonzero_ind = np.array(self.nonzero_ind)
        # --- END OF FIX ---

        if self.map is not None and self.nonzero_ind is None:
            self.map = self.map.astype(np.float32)
            self.nonzero_ind = np.array(np.nonzero(self.map)).T

        self.kernel_shape = (input_dim, self.units)
        
        if self.nonzero_ind is None:
             raise ValueError("A 'map' or 'nonzero_ind' must be provided to SparseTF layer.")

        nonzero_count = self.nonzero_ind.shape[0]

        self.kernel_vector = self.add_weight(name='kernel_vector',
                                             shape=(nonzero_count,),
                                             initializer=self.kernel_initializer,
                                             regularizer=self.kernel_regularizer,
                                             trainable=True, 
                                             constraint=self.kernel_constraint)
        if self.use_bias:
            self.bias = self.add_weight(shape=(self.units,),
                                        initializer=self.bias_initializer,
                                        name='bias',
                                        regularizer=self.bias_regularizer,
                                        constraint=self.bias_constraint)
        else:
            self.bias = None

        super(SparseTF, self).build(input_shape)

    def call(self, inputs):
        kernel = tf.scatter_nd(self.nonzero_ind, self.kernel_vector, self.kernel_shape)
        output = K.dot(inputs, kernel)

        if self.use_bias:
            output = K.bias_add(output, self.bias)
        if self.activation_fn is not None:
            output = self.activation_fn(output)

        return output

    def get_config(self):
        config = {
            'units': self.units,
            'activation': activations.serialize(self.activation_fn),
            'use_bias': self.use_bias,
            'nonzero_ind': self.nonzero_ind.tolist(), # Save as a list
            'kernel_initializer': initializers.serialize(self.kernel_initializer),
            'bias_initializer': initializers.serialize(self.bias_initializer),
            'W_regularizer': regularizers.serialize(self.kernel_regularizer),
            'bias_regularizer': regularizers.serialize(self.bias_regularizer),
            'kernel_constraint': constraints.serialize(self.kernel_constraint),
            'bias_constraint': constraints.serialize(self.bias_constraint)
        }
        base_config = super(SparseTF, self).get_config()
        return dict(list(base_config.items()) + list(config.items()))

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.units)
