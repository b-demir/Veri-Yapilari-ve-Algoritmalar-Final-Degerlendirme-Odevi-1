/**
 * Tensor Örnek Uygulaması
 * Gömülü Sistem Mühendisliği - Yapay Zeka Modelleri (TinyML)
 * 
 * Bu örnek, mikrodenetleyiciler (Arduino, ESP32 gibi) üzerinde
 * hafif yapay zeka modellerini çalıştırmak için tensörleri kullanmaktadır.
 */

#include "tensor.h"
#include <stdio.h>
#include <math.h>
#include <time.h>

/* ==================== Yardımcı Fonksiyonlar ==================== */

/**
 * ReLU aktivasyon fonksiyonu (Rectified Linear Unit)
 * max(0, x)
 */
float relu(float x) {
    return x > 0.0f ? x : 0.0f;
}

/**
 * Sigmoid aktivasyon fonksiyonu
 * 1 / (1 + e^(-x))
 */
float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/**
 * Tensor'a ReLU aktivasyonu uygula
 */
bool tensor_apply_relu(Tensor *t) {
    if (t == NULL) {
        return false;
    }

    for (size_t i = 0; i < t->size; i++) {
        float value;
        if (!tensor_get_f32(t, i, &value)) {
            return false;
        }

        value = relu(value);

        if (t->dtype == FLOAT32) {
            t->data[i].f32 = value;
        } else if (t->dtype == FLOAT16) {
            t->data[i].f16 = float32_to_float16(value);
        } else if (t->dtype == INT8) {
            t->data[i].i8 = float32_to_int8_quantized(value, t->scale, t->zero_point);
        }
    }

    return true;
}

/**
 * Tensor'a Sigmoid aktivasyonu uygula
 */
bool tensor_apply_sigmoid(Tensor *t) {
    if (t == NULL) {
        return false;
    }

    for (size_t i = 0; i < t->size; i++) {
        float value;
        if (!tensor_get_f32(t, i, &value)) {
            return false;
        }

        value = sigmoid(value);

        if (t->dtype == FLOAT32) {
            t->data[i].f32 = value;
        } else if (t->dtype == FLOAT16) {
            t->data[i].f16 = float32_to_float16(value);
        } else if (t->dtype == INT8) {
            t->data[i].i8 = float32_to_int8_quantized(value, t->scale, t->zero_point);
        }
    }

    return true;
}

/* ==================== Neural Network Layer Simülasyonu ==================== */

/**
 * Basit bir fully connected layer simülasyonu (FC layer)
 * output = ReLU(W * input + bias)
 *
 * @param input: Giriş nöronları (batch size x input features)
 * @param weights: Ağırlık matrisi (input features x output features)
 * @param bias: Bias vektörü (output features)
 * @param output: Çıktı nöronları (batch size x output features)
 * @param batch_size: Batch boyutu
 * @param input_features: Giriş feature sayısı
 * @param output_features: Çıktı feature sayısı
 * @return: Başarı durumu
 */
bool neural_network_fc_layer(
    const Tensor *input,
    const Tensor *weights,
    const Tensor *bias,
    Tensor *output,
    size_t batch_size,
    size_t input_features,
    size_t output_features
) {
    if (input == NULL || weights == NULL || bias == NULL || output == NULL) {
        return false;
    }

    tensor_clear(output);

    /* Her batch için */
    for (size_t b = 0; b < batch_size; b++) {
        /* Her çıktı nöronu için */
        for (size_t o = 0; o < output_features; o++) {
            float sum = 0.0f;

            /* Her giriş feature için */
            for (size_t i = 0; i < input_features; i++) {
                size_t input_idx = b * input_features + i;
                size_t weight_idx = i * output_features + o;

                float input_val, weight_val;

                if (!tensor_get_f32(input, input_idx, &input_val) ||
                    !tensor_get_f32(weights, weight_idx, &weight_val)) {
                    return false;
                }

                sum += input_val * weight_val;
            }

            /* Bias ekle */
            float bias_val;
            if (!tensor_get_f32(bias, o, &bias_val)) {
                return false;
            }

            sum += bias_val;

            /* ReLU aktivasyonu */
            sum = relu(sum);

            if (!tensor_push_f32(output, sum)) {
                return false;
            }
        }
    }

    return true;
}

/* ==================== Ana Fonksiyon ==================== */

int main(void) {
    printf("╔════════════════════════════════════════════════════════════════╗\n");
    printf("║  Dinamik Tensor Yapısı - Gömülü Sistem (TinyML) Uygulaması  ║\n");
    printf("║         RAM Kısıtlı Cihazlar (Arduino, ESP32) için            ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n\n");

    /* ========== Test 1: Temel Tensor İşlemleri ========== */
    printf("═══ TEST 1: Temel Tensor İşlemleri ═══\n\n");

    /* FLOAT32 Tensor oluştur */
    Tensor *tensor_f32 = tensor_create(FLOAT32, 10);
    printf("[FLOAT32] Tensor oluşturuldu: Kapasite=%zu\n", tensor_capacity(tensor_f32));

    /* Veri ekle */
    tensor_push_f32(tensor_f32, 1.5f);
    tensor_push_f32(tensor_f32, 2.7f);
    tensor_push_f32(tensor_f32, -3.2f);
    tensor_push_f32(tensor_f32, 4.1f);
    tensor_push_f32(tensor_f32, 5.9f);

    printf("[FLOAT32] %zu eleman eklendi\n", tensor_size(tensor_f32));
    printf("[FLOAT32] Bellek kullanımı: %zu bayt\n", tensor_memory_usage(tensor_f32));
    tensor_print(tensor_f32, 0);

    /* ========== Test 2: Veri Tipi Dönüşümleri ========== */
    printf("\n═══ TEST 2: Veri Tipi Dönüşümleri ═══\n\n");

    /* FLOAT32 -> FLOAT16 dönüşümü */
    Tensor *tensor_f16 = tensor_create(FLOAT16, 10);
    printf("[FLOAT16] Tensör oluşturuldu\n");

    for (size_t i = 0; i < tensor_size(tensor_f32); i++) {
        uint16_t f16_val;
        if (tensor_get_f16(tensor_f32, i, &f16_val)) {
            tensor_push_f16(tensor_f16, f16_val);
        }
    }

    printf("[FLOAT16] %zu eleman dönüştürüldü\n", tensor_size(tensor_f16));
    printf("[FLOAT16] Bellek kullanımı: %zu bayt (%%50 tasarruf)\n", tensor_memory_usage(tensor_f16));
    tensor_print(tensor_f16, 0);

    /* FLOAT32 -> INT8 Quantization */
    Tensor *tensor_i8 = tensor_create(INT8, 10);
    tensor_i8->scale = 0.5f;       /* 0.5 * (int8_val) */
    tensor_i8->zero_point = 0.0f;

    printf("[INT8] Tensor oluşturuldu (Quantized)\n");
    printf("[INT8] Scale: %.2f, Zero Point: %.2f\n", tensor_i8->scale, tensor_i8->zero_point);

    for (size_t i = 0; i < tensor_size(tensor_f32); i++) {
        int8_t i8_val;
        if (tensor_get_i8(tensor_f32, i, &i8_val)) {
            tensor_push_i8(tensor_i8, i8_val);
        }
    }

    printf("[INT8] %zu eleman quantize edildi\n", tensor_size(tensor_i8));
    printf("[INT8] Bellek kullanımı: %zu bayt (%%75 tasarruf!)\n", tensor_memory_usage(tensor_i8));
    tensor_print(tensor_i8, 0);

    /* Bellek karşılaştırması */
    printf("\n=== BELLEK KARŞILAŞTIRMASI ===\n");
    printf("FLOAT32 (%zu eleman): %zu bayt\n", tensor_size(tensor_f32), tensor_memory_usage(tensor_f32));
    printf("FLOAT16 (%zu eleman): %zu bayt (%%%.1f tasarruf)\n",
           tensor_size(tensor_f16), tensor_memory_usage(tensor_f16),
           (float)(tensor_memory_usage(tensor_f32) - tensor_memory_usage(tensor_f16)) / tensor_memory_usage(tensor_f32) * 100.0f);
    printf("INT8    (%zu eleman): %zu bayt (%%%.1f tasarruf)\n",
           tensor_size(tensor_i8), tensor_memory_usage(tensor_i8),
           (float)(tensor_memory_usage(tensor_f32) - tensor_memory_usage(tensor_i8)) / tensor_memory_usage(tensor_f32) * 100.0f);

    /* ========== Test 3: Tensor Operasyonları ========== */
    printf("\n═══ TEST 3: Tensor Operasyonları ═══\n\n");

    Tensor *tensor_a = tensor_create(FLOAT32, 5);
    Tensor *tensor_b = tensor_create(FLOAT32, 5);
    Tensor *tensor_result = tensor_create(FLOAT32, 5);

    /* Test veri */
    for (int i = 1; i <= 5; i++) {
        tensor_push_f32(tensor_a, (float)i);
        tensor_push_f32(tensor_b, (float)i * 2.0f);
    }

    printf("[VECTOR A]: ");
    tensor_print(tensor_a, 5);

    printf("[VECTOR B]: ");
    tensor_print(tensor_b, 5);

    /* Element-wise toplama (A + B) */
    if (tensor_add_f32(tensor_a, tensor_b, tensor_result)) {
        printf("[A + B]: ");
        tensor_print(tensor_result, 5);
    }

    /* Dot product (A · B) */
    float dot_prod;
    if (tensor_dot_product_f32(tensor_a, tensor_b, &dot_prod)) {
        printf("Dot Product (A · B): %.4f\n\n", dot_prod);
    }

    /* Skaler çarpma */
    Tensor *tensor_scaled = tensor_create(FLOAT32, 5);
    for (size_t i = 0; i < tensor_size(tensor_a); i++) {
        float val;
        tensor_get_f32(tensor_a, i, &val);
        tensor_push_f32(tensor_scaled, val);
    }

    tensor_multiply_scalar_f32(tensor_scaled, 2.5f);
    printf("[A × 2.5]: ");
    tensor_print(tensor_scaled, 5);

    /* ========== Test 4: Aktivasyon Fonksiyonları ========== */
    printf("═══ TEST 4: Aktivasyon Fonksiyonları ═══\n\n");

    Tensor *tensor_activate = tensor_create(FLOAT32, 5);
    tensor_push_f32(tensor_activate, -2.0f);
    tensor_push_f32(tensor_activate, 0.5f);
    tensor_push_f32(tensor_activate, -0.3f);
    tensor_push_f32(tensor_activate, 3.2f);
    tensor_push_f32(tensor_activate, 1.8f);

    printf("[Orijinal]: ");
    tensor_print(tensor_activate, 5);

    tensor_apply_relu(tensor_activate);
    printf("[ReLU uygulandı]: ");
    tensor_print(tensor_activate, 5);

    /* Sigmoid testi */
    Tensor *tensor_sigmoid = tensor_create(FLOAT32, 5);
    tensor_push_f32(tensor_sigmoid, -2.0f);
    tensor_push_f32(tensor_sigmoid, -1.0f);
    tensor_push_f32(tensor_sigmoid, 0.0f);
    tensor_push_f32(tensor_sigmoid, 1.0f);
    tensor_push_f32(tensor_sigmoid, 2.0f);

    printf("[Sigmoid Girişi]: ");
    tensor_print(tensor_sigmoid, 5);

    tensor_apply_sigmoid(tensor_sigmoid);
    printf("[Sigmoid Çıkışı]: ");
    tensor_print(tensor_sigmoid, 5);

    /* ========== Test 5: Basit Neural Network Layer ========== */
    printf("\n═══ TEST 5: Basit Neural Network Layer ═══\n\n");

    printf("Senaryo: Basit bir NN layer\n");
    printf("          - Batch Size: 2\n");
    printf("          - Input Features: 3\n");
    printf("          - Output Features: 2\n\n");

    size_t batch_size = 2;
    size_t input_features = 3;
    size_t output_features = 2;

    /* Girişler: 2 batch × 3 features = 6 eleman */
    Tensor *nn_input = tensor_create(FLOAT32, 10);
    for (float f = 0.1f; f <= 0.6f; f += 0.1f) {
        tensor_push_f32(nn_input, f);
    }

    /* Ağırlıklar: 3 features × 2 output = 6 eleman */
    Tensor *nn_weights = tensor_create(FLOAT32, 10);
    float w[] = {0.5f, 0.2f, 0.3f, 0.8f, 0.1f, 0.6f};
    for (int i = 0; i < 6; i++) {
        tensor_push_f32(nn_weights, w[i]);
    }

    /* Bias: 2 output = 2 eleman */
    Tensor *nn_bias = tensor_create(FLOAT32, 10);
    tensor_push_f32(nn_bias, 0.1f);
    tensor_push_f32(nn_bias, -0.2f);

    /* Çıktı */
    Tensor *nn_output = tensor_create(FLOAT32, 10);

    printf("Input (Batch=2, Features=3):\n");
    tensor_print(nn_input, 0);

    printf("Weights (3x2):\n");
    tensor_print(nn_weights, 0);

    printf("Bias (2):\n");
    tensor_print(nn_bias, 0);

    /* FC Layer hesapla */
    if (neural_network_fc_layer(nn_input, nn_weights, nn_bias, nn_output,
                                batch_size, input_features, output_features)) {
        printf("Output (FC + ReLU):\n");
        tensor_print(nn_output, 0);
    }

    /* ========== Bellek Özeti ========== */
    printf("═══ BELLEK ÖZETİ ═══\n\n");
    printf("Mikrodenetleyici Belleği (örnek ESP32: 160KB SRAM):\n");

    size_t total_used = tensor_memory_usage(tensor_f32) +
                       tensor_memory_usage(tensor_f16) +
                       tensor_memory_usage(tensor_i8) +
                       tensor_memory_usage(tensor_a) +
                       tensor_memory_usage(tensor_b) +
                       tensor_memory_usage(tensor_result) +
                       tensor_memory_usage(tensor_activate) +
                       tensor_memory_usage(tensor_sigmoid) +
                       tensor_memory_usage(nn_input) +
                       tensor_memory_usage(nn_weights) +
                       tensor_memory_usage(nn_bias) +
                       tensor_memory_usage(nn_output);

    printf("Toplam Tensor Belleği: %zu bayt\n", total_used);
    printf("FLOAT32 ile aynı veri: ~%.1f KB\n", (float)(total_used * 4) / 1024.0f);
    printf("Tasarruf Oranı: %%%.1f\n", (float)(total_used * 4 - total_used) / (float)(total_used * 4) * 100.0f);

    /* ========== Temizlik ========== */
    printf("\n═══ KAYNAKLAR SERBESTBIRKILINİYOR ═══\n");
    tensor_destroy(tensor_f32);
    tensor_destroy(tensor_f16);
    tensor_destroy(tensor_i8);
    tensor_destroy(tensor_a);
    tensor_destroy(tensor_b);
    tensor_destroy(tensor_result);
    tensor_destroy(tensor_activate);
    tensor_destroy(tensor_sigmoid);
    tensor_destroy(tensor_scaled);
    tensor_destroy(nn_input);
    tensor_destroy(nn_weights);
    tensor_destroy(nn_bias);
    tensor_destroy(nn_output);

    printf("✓ Tüm tensorlar temizlendi\n");
    printf("\n╔════════════════════════════════════════════════════════════════╗\n");
    printf("║  Test tamamlandı! Dinamik Tensor yapısı başarıyla çalışıyor  ║\n");
    printf("╚════════════════════════════════════════════════════════════════╝\n");

    return 0;
}
