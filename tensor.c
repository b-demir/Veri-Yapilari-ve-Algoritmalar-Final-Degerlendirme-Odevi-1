#include "tensor.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdbool.h>

/* ==================== Yaşam Döngüsü ==================== */

Tensor* tensor_create(DataType dtype, size_t capacity) {
    if (capacity == 0) {
        capacity = 10;  /* Varsayılan kapasite */
    }

    Tensor *t = (Tensor *)malloc(sizeof(Tensor));
    if (t == NULL) {
        return NULL;
    }

    t->data = (TensorValue *)malloc(sizeof(TensorValue) * capacity);
    if (t->data == NULL) {
        free(t);
        return NULL;
    }

    t->dtype = dtype;
    t->size = 0;
    t->capacity = capacity;
    t->scale = 1.0f;
    t->zero_point = 0.0f;

    return t;
}

void tensor_destroy(Tensor *t) {
    if (t != NULL) {
        if (t->data != NULL) {
            free(t->data);
        }
        free(t);
    }
}

bool tensor_resize(Tensor *t, size_t new_capacity) {
    if (t == NULL || new_capacity == 0) {
        return false;
    }

    if (new_capacity < t->size) {
        t->size = new_capacity;  /* Veri kaybı */
    }

    TensorValue *new_data = (TensorValue *)realloc(t->data, sizeof(TensorValue) * new_capacity);
    if (new_data == NULL) {
        return false;
    }

    t->data = new_data;
    t->capacity = new_capacity;
    return true;
}

/* ==================== Veri Ekleme ==================== */

bool tensor_push_f32(Tensor *t, float value) {
    if (t == NULL || t->dtype != FLOAT32) {
        return false;
    }

    if (t->size >= t->capacity) {
        size_t new_capacity = t->capacity * 2;
        if (!tensor_resize(t, new_capacity)) {
            return false;
        }
    }

    t->data[t->size].f32 = value;
    t->size++;
    return true;
}

bool tensor_push_f16(Tensor *t, uint16_t value) {
    if (t == NULL || t->dtype != FLOAT16) {
        return false;
    }

    if (t->size >= t->capacity) {
        size_t new_capacity = t->capacity * 2;
        if (!tensor_resize(t, new_capacity)) {
            return false;
        }
    }

    t->data[t->size].f16 = value;
    t->size++;
    return true;
}

bool tensor_push_i8(Tensor *t, int8_t value) {
    if (t == NULL || t->dtype != INT8) {
        return false;
    }

    if (t->size >= t->capacity) {
        size_t new_capacity = t->capacity * 2;
        if (!tensor_resize(t, new_capacity)) {
            return false;
        }
    }

    t->data[t->size].i8 = value;
    t->size++;
    return true;
}

bool tensor_remove_at(Tensor *t, size_t index) {
    if (t == NULL || index >= t->size) {
        return false;
    }

    /* Silinen elemanın yerine son elemanı kopyala */
    memmove(&t->data[index], &t->data[index + 1],
            (t->size - index - 1) * sizeof(TensorValue));
    t->size--;
    return true;
}

void tensor_clear(Tensor *t) {
    if (t != NULL) {
        t->size = 0;
    }
}

/* ==================== Veri Erişimi ==================== */

bool tensor_get_f32(const Tensor *t, size_t index, float *out) {
    if (t == NULL || index >= t->size || out == NULL) {
        return false;
    }

    if (t->dtype == FLOAT32) {
        *out = t->data[index].f32;
        return true;
    } else if (t->dtype == FLOAT16) {
        *out = float16_to_float32(t->data[index].f16);
        return true;
    } else if (t->dtype == INT8) {
        *out = int8_quantized_to_float32(t->data[index].i8, t->scale, t->zero_point);
        return true;
    }

    return false;
}

bool tensor_get_f16(const Tensor *t, size_t index, uint16_t *out) {
    if (t == NULL || index >= t->size || out == NULL) {
        return false;
    }

    if (t->dtype == FLOAT16) {
        *out = t->data[index].f16;
        return true;
    } else if (t->dtype == FLOAT32) {
        *out = float32_to_float16(t->data[index].f32);
        return true;
    } else if (t->dtype == INT8) {
        float f32 = int8_quantized_to_float32(t->data[index].i8, t->scale, t->zero_point);
        *out = float32_to_float16(f32);
        return true;
    }

    return false;
}

bool tensor_get_i8(const Tensor *t, size_t index, int8_t *out) {
    if (t == NULL || index >= t->size || out == NULL) {
        return false;
    }

    if (t->dtype == INT8) {
        *out = t->data[index].i8;
        return true;
    } else if (t->dtype == FLOAT32) {
        *out = float32_to_int8_quantized(t->data[index].f32, t->scale, t->zero_point);
        return true;
    } else if (t->dtype == FLOAT16) {
        float f32 = float16_to_float32(t->data[index].f16);
        *out = float32_to_int8_quantized(f32, t->scale, t->zero_point);
        return true;
    }

    return false;
}

TensorValue tensor_get_raw(const Tensor *t, size_t index) {
    TensorValue empty = {0};
    if (t == NULL || index >= t->size) {
        return empty;
    }
    return t->data[index];
}

/* ==================== Veri Tipi Dönüşümü ==================== */

/**
 * IEEE 754 Half-Precision (16-bit) float dönüşümleri
 */
uint16_t float32_to_float16(float f32) {
    uint32_t f32_bits;
    memcpy(&f32_bits, &f32, sizeof(float));
    uint16_t f16 = 0;

    /* İşaret biti */
    uint16_t sign = (f32_bits >> 31) & 0x1;

    /* Exponent ve mantissa */
    uint16_t exp = (f32_bits >> 23) & 0xFF;
    uint32_t mantissa = f32_bits & 0x7FFFFF;

    if (exp == 255) {
        /* Infinity veya NaN */
        f16 = (sign << 15) | 0x7C00;
        if (mantissa != 0) {
            f16 |= 0x200;  /* NaN mantissa biti */
        }
    } else if (exp == 0 && mantissa == 0) {
        /* Zero */
        f16 = sign << 15;
    } else if (exp <= 112) {
        /* Underflow -> Zero */
        f16 = sign << 15;
    } else if (exp >= 143) {
        /* Overflow -> Infinity */
        f16 = (sign << 15) | 0x7C00;
    } else {
        /* Normal durum */
        exp = exp - 112;
        mantissa = mantissa >> 13;
        f16 = (sign << 15) | (exp << 10) | mantissa;
    }

    return f16;
}

float float16_to_float32(uint16_t f16) {
    uint32_t f32 = 0;

    /* İşaret biti */
    uint16_t sign = (f16 >> 15) & 0x1;

    /* Exponent ve mantissa */
    uint16_t exp = (f16 >> 10) & 0x1F;
    uint16_t mantissa = f16 & 0x3FF;

    if (exp == 31) {
        /* Infinity veya NaN */
        f32 = (sign << 31) | 0x7F800000;
        if (mantissa != 0) {
            f32 |= 0x400000;  /* NaN mantissa biti */
        }
    } else if (exp == 0 && mantissa == 0) {
        /* Zero */
        f32 = sign << 31;
    } else if (exp == 0) {
        /* Subnormal */
        f32 = (sign << 31) | ((exp + 112) << 23) | (mantissa << 13);
    } else {
        /* Normal */
        f32 = (sign << 31) | ((exp + 112) << 23) | (mantissa << 13);
    }

    float result;
    memcpy(&result, &f32, sizeof(float));
    return result;
}

int8_t float32_to_int8_quantized(float f32, float scale, float zero_point) {
    float scaled = f32 / scale + zero_point;

    /* Clamp to int8 range */
    if (scaled > 127.0f) {
        return 127;
    } else if (scaled < -128.0f) {
        return -128;
    } else {
        return (int8_t)roundf(scaled);
    }
}

float int8_quantized_to_float32(int8_t i8, float scale, float zero_point) {
    return (float)(i8 - zero_point) * scale;
}

/* ==================== İşlemler ==================== */

bool tensor_add_f32(const Tensor *a, const Tensor *b, Tensor *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return false;
    }

    if (a->size != b->size) {
        return false;
    }

    tensor_clear(result);

    for (size_t i = 0; i < a->size; i++) {
        float val_a, val_b;
        if (!tensor_get_f32(a, i, &val_a) || !tensor_get_f32(b, i, &val_b)) {
            return false;
        }

        if (!tensor_push_f32(result, val_a + val_b)) {
            return false;
        }
    }

    return true;
}

bool tensor_multiply_scalar_f32(Tensor *t, float scalar) {
    if (t == NULL) {
        return false;
    }

    for (size_t i = 0; i < t->size; i++) {
        float value;
        if (!tensor_get_f32(t, i, &value)) {
            return false;
        }

        value *= scalar;

        if (t->dtype == FLOAT32) {
            t->data[i].f32 = value;
        } else if (t->dtype == FLOAT16) {
            t->data[i].f16 = float32_to_float16(value);
        } else if (t->dtype == INT8) {
            t->data[i].i8 = float32_to_int8_quantized(value, t->scale, t->zero_point);
        } else {
            return false;
        }
    }

    return true;
}

bool tensor_dot_product_f32(const Tensor *a, const Tensor *b, float *result) {
    if (a == NULL || b == NULL || result == NULL) {
        return false;
    }

    if (a->size != b->size) {
        return false;
    }

    float sum = 0.0f;

    for (size_t i = 0; i < a->size; i++) {
        float val_a, val_b;
        if (!tensor_get_f32(a, i, &val_a) || !tensor_get_f32(b, i, &val_b)) {
            return false;
        }

        sum += val_a * val_b;
    }

    *result = sum;
    return true;
}

/* ==================== Bilgi ==================== */

size_t tensor_size(const Tensor *t) {
    return (t != NULL) ? t->size : 0;
}

size_t tensor_capacity(const Tensor *t) {
    return (t != NULL) ? t->capacity : 0;
}

DataType tensor_dtype(const Tensor *t) {
    if (t == NULL) {
        return FLOAT32;
    }
    return t->dtype;
}

size_t tensor_memory_usage(const Tensor *t) {
    if (t == NULL) {
        return 0;
    }

    size_t element_size = sizeof(TensorValue);
    return (t->capacity * element_size) + sizeof(Tensor);
}

const char* tensor_dtype_name(DataType dtype) {
    switch (dtype) {
        case FLOAT32:
            return "FLOAT32 (32-bit)";
        case FLOAT16:
            return "FLOAT16 (16-bit)";
        case INT8:
            return "INT8 (8-bit quantized)";
        default:
            return "UNKNOWN";
    }
}

/* ==================== Debugging ==================== */

void tensor_print(const Tensor *t, size_t max_elements) {
    if (t == NULL) {
        printf("Tensor: NULL\n");
        return;
    }

    printf("=== Tensor Info ===\n");
    printf("Data Type: %s\n", tensor_dtype_name(t->dtype));
    printf("Size: %zu / Capacity: %zu\n", t->size, t->capacity);
    printf("Memory Usage: %zu bytes\n", tensor_memory_usage(t));

    if (t->dtype == INT8) {
        printf("Quantization Scale: %.6f\n", t->scale);
        printf("Quantization Zero Point: %.6f\n", t->zero_point);
    }

    printf("\nElements (FLOAT32):\n");

    size_t print_count = (max_elements == 0 || max_elements > t->size) ? t->size : max_elements;

    for (size_t i = 0; i < print_count; i++) {
        float value;
        if (tensor_get_f32(t, i, &value)) {
            if (i % 8 == 0) {
                printf("  ");
            }
            printf("%10.6f ", value);
            if ((i + 1) % 8 == 0) {
                printf("\n");
            }
        }
    }

    if (print_count % 8 != 0) {
        printf("\n");
    }

    if (max_elements != 0 && max_elements < t->size) {
        printf("... (and %zu more elements)\n", t->size - max_elements);
    }

    printf("\n");
}
