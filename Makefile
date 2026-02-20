CC = gcc
CFLAGS = -Wall -Wextra -std=c99 -lm -g -O2 -finput-charset=UTF-8 -fexec-charset=UTF-8
LDFLAGS = -lm

SRCS = tensor.c example.c
OBJS = $(SRCS:.c=.o)
TARGET = tensor_demo

# Varsayılan hedef
all: $(TARGET)

# Çalıştırılabilir dosya oluştur
$(TARGET): $(OBJS)
	$(CC) $(CFLAGS) -o $(TARGET) $(OBJS) $(LDFLAGS)
	@echo "✓ Başarıyla derlendi: $(TARGET)"

# Object dosyalarını derle
%.o: %.c
	$(CC) $(CFLAGS) -c $< -o $@

# Programı çalıştır
run: $(TARGET)
	@echo "════════════════════════════════════════════════════"
	@echo "Tensor Demo Programı Çalıştırılıyor..."
	@echo "════════════════════════════════════════════════════"
	@./$(TARGET)

# Temizle
clean:
	@cmd /c "del /Q $(OBJS) $(TARGET) 2>nul || exit /b 0"
	@echo "Dosyalar temizlendi"

# Yeniden derle ve çalıştır
rebuild: clean all

# Help
help:
	@echo "Makefile Hedefleri:"
	@echo "  make       - Programı derle"
	@echo "  make run   - Programı derle ve çalıştır"
	@echo "  make clean - Derlenmiş dosyaları sil"
	@echo "  make rebuild - Yeniden derle"

.PHONY: all run clean rebuild help
