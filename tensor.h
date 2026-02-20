#ifndef TENSOR_H
#define TENSOR_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

/**
 * Desteklenen veri tipleri
 * FLOAT32: 32-bit IEEE 754 (standart float)
 * FLOAT16: 16-bit half-precision (binary16)
 * INT8: 8-bit işaretli tamsayı (quantized)
 */
typedef enum {
    FLOAT32 = 0,
    FLOAT16 = 1,
    INT8 = 2
} DataType;

/**
 * Dinamik tensor değeri - union kullanarak aynı bellek alanında
 * farklı veri tiplerini saklama
 */
typedef union {
    float f32;      /**< 32-bit float değer */
    uint16_t f16;   /**< 16-bit half-precision float değer */
    int8_t i8;      /**< 8-bit quantized integer değer */
} TensorValue;

/**
 * Tensor yapısı - RAM kısıtlı cihazlar için optimize edilmiş
 */
typedef struct {
    TensorValue *data;      /**< Veri dizisi */
    DataType dtype;         /**< Veri tipi */
    size_t size;           /**< Kullanılan eleman sayısı */
    size_t capacity;       /**< Ayrılan kapasite */
    float scale;           /**< Quantization scale (INT8 için) */
    float zero_point;      /**< Quantization zero point (INT8 için) */
} Tensor;

/* ==================== Tensor Yaşam Döngüsü ==================== */

/**
 * Yeni bir tensor oluşturur
 * @param dtype: Veri tipi
 * @param capacity: İlk kapasite
 * @return: Oluşturulan tensor veya NULL (hata durumunda)
 */
Tensor* tensor_create(DataType dtype, size_t capacity);

/**
 * Tensoru serbest bırakır
 * @param t: Serbest bırakılacak tensor
 */
void tensor_destroy(Tensor *t);

/**
 * Tensoru yeniden boyutlandırır
 * @param t: Tensor
 * @param new_capacity: Yeni kapasite
 * @return: Başarı durumu
 */
bool tensor_resize(Tensor *t, size_t new_capacity);

/* ==================== Veri Ekleme ve Silme ==================== */

/**
 * Float32 değeri tensor'a ekler
 * @param t: Tensor
 * @param value: Eklenecek değer
 * @return: Başarı durumu
 */
bool tensor_push_f32(Tensor *t, float value);

/**
 * Float16 değeri tensor'a ekler (uint16_t olarak)
 * @param t: Tensor
 * @param value: Eklenecek değer
 * @return: Başarı durumu
 */
bool tensor_push_f16(Tensor *t, uint16_t value);

/**
 * Int8 değeri tensor'a ekler
 * @param t: Tensor
 * @param value: Eklenecek değer
 * @return: Başarı durumu
 */
bool tensor_push_i8(Tensor *t, int8_t value);

/**
 * Belirli indexteki elemanı siler
 * @param t: Tensor
 * @param index: Silinecek indeks
 * @return: Başarı durumu
 */
bool tensor_remove_at(Tensor *t, size_t index);

/**
 * Tensor'u temizler (size = 0 yapar)
 * @param t: Tensor
 */
void tensor_clear(Tensor *t);

/* ==================== Veri Erişimi ==================== */

/**
 * Belirli indexteki elemanı Float32 olarak alır
 * @param t: Tensor
 * @param index: İndeks
 * @param out: Çıktı değeri (pointer)
 * @return: Başarı durumu
 */
bool tensor_get_f32(const Tensor *t, size_t index, float *out);

/**
 * Belirli indexteki elemanı Float16 olarak alır
 * @param t: Tensor
 * @param index: İndeks
 * @param out: Çıktı değeri (pointer)
 * @return: Başarı durumu
 */
bool tensor_get_f16(const Tensor *t, size_t index, uint16_t *out);

/**
 * Belirli indexteki elemanı Int8 olarak alır
 * @param t: Tensor
 * @param index: İndeks
 * @param out: Çıktı değeri (pointer)
 * @return: Başarı durumu
 */
bool tensor_get_i8(const Tensor *t, size_t index, int8_t *out);

/**
 * Belirli indexteki elemanı herhangi bir tipte alır
 * @param t: Tensor
 * @param index: İndeks
 * @return: TensorValue (union)
 */
TensorValue tensor_get_raw(const Tensor *t, size_t index);

/* ==================== Veri Tipi Dönüşümü ==================== */

/**
 * Float32 değerini Float16'ya dönüştürür
 * @param f32: 32-bit float değer
 * @return: 16-bit float (uint16_t olarak)
 */
uint16_t float32_to_float16(float f32);

/**
 * Float16 değerini Float32'ye dönüştürür
 * @param f16: 16-bit float (uint16_t olarak)
 * @return: 32-bit float değer
 */
float float16_to_float32(uint16_t f16);

/**
 * Float32 değerini Int8'e quantize eder
 * @param f32: 32-bit float değer
 * @param scale: Quantization scale
 * @param zero_point: Quantization zero point
 * @return: Quantized int8 değer
 */
int8_t float32_to_int8_quantized(float f32, float scale, float zero_point);

/**
 * Int8 quantized değerini Float32'ye dönüştürür
 * @param i8: 8-bit quantized değer
 * @param scale: Quantization scale
 * @param zero_point: Quantization zero point
 * @return: 32-bit float değer
 */
float int8_quantized_to_float32(int8_t i8, float scale, float zero_point);

/* ==================== İşlemler ==================== */

/**
 * İki tensoru element-wise olarak toplama (Float32)
 * @param a: Birinci tensor
 * @param b: İkinci tensor
 * @param result: Sonuç tensor
 * @return: Başarı durumu
 */
bool tensor_add_f32(const Tensor *a, const Tensor *b, Tensor *result);

/**
 * Tensor'un tüm elemanlarını skalerle çarpma
 * @param t: Tensor
 * @param scalar: Skaler değer
 * @return: Başarı durumu
 */
bool tensor_multiply_scalar_f32(Tensor *t, float scalar);

/**
 * Dot product hesapla (Float32)
 * @param a: Birinci tensor
 * @param b: İkinci tensor
 * @param result: Sonuç
 * @return: Başarı durumu
 */
bool tensor_dot_product_f32(const Tensor *a, const Tensor *b, float *result);

/* ==================== Bilgi ==================== */

/**
 * Tensor'un elemanlarının sayısını alır
 * @param t: Tensor
 * @return: Eleman sayısı
 */
size_t tensor_size(const Tensor *t);

/**
 * Tensor'un kapasitesini alır
 * @param t: Tensor
 * @return: Kapasite
 */
size_t tensor_capacity(const Tensor *t);

/**
 * Tensor'un veri tipini alır
 * @param t: Tensor
 * @return: Veri tipi
 */
DataType tensor_dtype(const Tensor *t);

/**
 * Tensor'un byte cinsinden bellek kullanımını alır
 * @param t: Tensor
 * @return: Bellek kullanımı (bayt)
 */
size_t tensor_memory_usage(const Tensor *t);

/**
 * Veri tipi ismini string olarak alır
 * @param dtype: Veri tipi
 * @return: Veri tipi ismi
 */
const char* tensor_dtype_name(DataType dtype);

/* ==================== Debugging ==================== */

/**
 * Tensor'u yazdırır
 * @param t: Tensor
 * @param max_elements: Yazdırılacak maksimum eleman (0 = tümü)
 */
void tensor_print(const Tensor *t, size_t max_elements);

#endif /* TENSOR_H */
