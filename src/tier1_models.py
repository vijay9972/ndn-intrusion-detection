# src/tier1_models.py
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (LSTM, GRU, Conv1D, GlobalMaxPooling1D, 
                                     GlobalAveragePooling1D, Dense, Dropout, 
                                     Input, Bidirectional, Multiply, Softmax)

def build_bilstm_attention(input_shape):
    inputs = Input(shape=input_shape)
    
    # 1. Bidirectional LSTM
    lstm_out = Bidirectional(LSTM(64, return_sequences=True))(inputs)
    lstm_out = Dropout(0.2)(lstm_out)
    
    # 2. The Attention Mechanism
    attention_scores = Dense(1, activation='tanh')(lstm_out)
    
    # --- THE FIX ---
    # Explicitly tell Softmax to apply across the 10 time steps (axis=1)
    attention_weights = Softmax(axis=1)(attention_scores)
    
    # Multiply the LSTM outputs by their importance weights
    context_vector = Multiply()([lstm_out, attention_weights])
    
    # Compress the 10 time steps down
    x = GlobalAveragePooling1D()(context_vector)
    
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='sigmoid', name='bilstm_attn_output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="BiLSTM_Attention")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_bigru(input_shape):
    inputs = Input(shape=input_shape)
    x = Bidirectional(GRU(64, return_sequences=False))(inputs)
    x = Dropout(0.2)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='sigmoid', name='bigru_output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="BiGRU_Base")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def build_cnn(input_shape):
    inputs = Input(shape=input_shape)
    x = Conv1D(filters=64, kernel_size=3, activation='relu', padding='same')(inputs)
    x = Conv1D(filters=128, kernel_size=3, activation='relu', padding='same')(x)
    x = GlobalMaxPooling1D()(x)
    x = Dropout(0.3)(x)
    x = Dense(32, activation='relu')(x)
    outputs = Dense(1, activation='sigmoid', name='cnn_output')(x)
    
    model = Model(inputs=inputs, outputs=outputs, name="CNN_Deep")
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model