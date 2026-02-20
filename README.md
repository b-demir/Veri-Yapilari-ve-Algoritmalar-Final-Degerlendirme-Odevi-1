# 🧠 Dinamik Tensor Yapısı – TinyML için C Kütüphanesi

## 📌 Proje Tanımı

Bu proje, RAM kısıtlı mikrodenetleyicilerde (Arduino, ESP32 vb.) yapay zeka modellerini çalıştırabilmek amacıyla geliştirilmiş dinamik bir **Tensor veri yapısının C dili ile gerçekleştirilmesini** içermektedir.

Tensor yapısı tek bir veri modeli içinde aşağıdaki formatlarda veri saklayabilir:

* FLOAT32 (32-bit float)
* FLOAT16 (16-bit half precision float)
* INT8 (8-bit quantized integer)

Bu yapı, yüksek seviyeli makine öğrenmesi kütüphanelerindeki tensor mantığının **gömülü sistemlere uygun düşük seviyeli C implementasyonudur.**

---

## 🎯 Amaç

Mikrodenetleyiciler:

* düşük RAM kapasitesine sahiptir
* çoğu zaman donanımsal floating-point desteği sınırlıdır
* enerji ve performans açısından kısıtlıdır

Standart `float` dizileri bellek tüketimini hızla artırır.

Bu proje ile:

* Aynı Tensor yapısı içinde farklı veri tipleri kullanılabilir
* Quantization ile ciddi bellek tasarrufu sağlanır
* Runtime’da veri tipi dönüşümü yapılabilir
* TinyML uygulamaları için temel tensor altyapısı oluşturulur

---

## 🧠 Tensor Nedir?

Tensor, çok boyutlu veri dizisidir ve:

* Makine öğrenmesi
* Yapay sinir ağları
* Görüntü işleme
* Sinyal işleme

gibi alanlarda kullanılır.

| Veri            | Tensor tipi |
| --------------- | ----------- |
| Tek değer       | Scalar      |
| Sensör dizisi   | Vector      |
| Görüntü         | Matrix      |
| Görüntü batch’i | Tensor      |

Bu projede tensor:

* dinamik kapasiteye sahip
* tip dönüşümü destekleyen
* bellek optimize edilmiş

şekilde tasarlanmıştır.

---

## 🏗️ Mimari Tasarım

### Tensor Yapısı

Tensor şu bilgileri içerir:

* veri dizisi (`TensorValue *data`)
* veri tipi (`DataType dtype`)
* eleman sayısı (`size`)
* kapasite (`capacity`)
* quantization parametreleri (`scale`, `zero_point`)

---

### 🔁 Union Kullanımı

```c
typedef union {
    float f32;
    uint16_t f16;
    int8_t i8;
} TensorValue;
```

Union sayesinde:

* Aynı bellek alanı farklı veri tipleri için kullanılır
* Bellek tüketimi azaltılır
* Runtime veri tipi değişimi mümkün olur

---

## 🔄 Veri Tipi Dönüşümleri

Projede aşağıdaki dönüşümler bulunmaktadır:

* FLOAT32 → FLOAT16
* FLOAT16 → FLOAT32
* FLOAT32 → INT8 (Quantization)
* INT8 → FLOAT32 (Dequantization)

Quantization formülü:

```
quantized = round(float / scale + zero_point)
float     = (quantized - zero_point) * scale
```

---

## 📉 Quantization Nedir?

Quantization, yüksek hassasiyetli sayıları düşük bitli sayılara dönüştürme işlemidir.

Avantajları:

* Daha az bellek kullanımı
* Daha hızlı hesaplama
* Daha düşük enerji tüketimi

Bu projede:

* FLOAT32 → INT8 dönüşümü yapılmaktadır
* scale ve zero_point kullanılmaktadır
* Bellek tasarrufu çıktılarda gösterilmektedir

---

## 🧪 Örnek Uygulama (example.c)

Demo programı aşağıdaki testleri içerir:

### ✔ Test 1 — Temel Tensor İşlemleri

* Tensor oluşturma
* Veri ekleme
* Bellek kullanımını ölçme
* Tensor yazdırma

### ✔ Test 2 — Veri Tipi Dönüşümleri

* FLOAT32 → FLOAT16 dönüşümü
* FLOAT32 → INT8 quantization
* Bellek karşılaştırması

### ✔ Test 3 — Matematiksel Operasyonlar

* Element-wise toplama
* Dot product
* Skaler çarpma

### ✔ Test 4 — Aktivasyon Fonksiyonları

* ReLU aktivasyonu
* Sigmoid aktivasyonu

Tensor üzerindeki değerler:

* önce float olarak okunur
* sonra tensor tipine göre tekrar yazılır

Bu sayede farklı veri tiplerinde çalışabilir.

---

### ✔ Test 5 — Basit Neural Network Layer Simülasyonu

Fully Connected Layer hesaplaması yapılır:

```
output = ReLU(W * input + bias)
```

Destekler:

* batch işlemi
* matris çarpımı
* bias ekleme
* aktivasyon uygulama

---

## 🐞 Debugger ile İnceleme

Debugger kullanırken kontrol edilmesi önerilen noktalar:

* `tensor_create`
* `tensor_push_*`
* `tensor_get_f32`
* quantization dönüşümleri
* FC layer hesaplama döngüsü

İzlenmesi önerilen değişkenler:

* `t->dtype`
* `t->size`
* `t->capacity`
* `t->data[i]`
* `scale`
* `zero_point`

---

## 🛠️ Derleme ve Çalıştırma

### Linux / macOS

```
make
make run
```

### Windows (MinGW)

```
# Klonla
git clone https://github.com/b-demir/Veri-Yapilari-ve-Algoritmalar-Final-Degerlendirme-Odevi-1.git
cd Veri-Yapilari-ve-Algoritmalar-Final-Degerlendirme-Odevi-1

# Derle
gcc tensor.c example.c -o tensor_demo -lm

# Çalıştır
./tensor_demo
```

---

## 📁 Proje Yapısı

```
.
├── tensor.h      # Tensor veri yapısı ve API tanımları
├── tensor.c      # Tensor implementasyonu
├── example.c     # Demo uygulama ve TinyML simülasyonu
├── Makefile      # Derleme komutları
└── README.md
```

---

## 💻 Kullanılan Teknolojiler

* Programlama dili: C (C99 standardı)
* Derleyici: GCC
* Matematik kütüphanesi: math.h
* Bellek yönetimi: malloc / realloc / free
