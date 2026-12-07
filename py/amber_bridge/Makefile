CC      := gcc
FC      := gfortran
CFLAGS  := -O2 -fPIC -Wall -Wextra -std=c11
FFLAGS  := -O2 -fPIC -Wall -Wno-unused-dummy-argument

.PHONY: all clean

all: liblio-g2g.so libg2g.so

lio_jax_ipc.o: lio_jax_ipc.c
	$(CC) $(CFLAGS) -c $< -o $@

lio_amber_shim.o: lio_amber_shim.f90
	$(FC) $(FFLAGS) -c $< -o $@

liblio-g2g.so: lio_amber_shim.o lio_jax_ipc.o
	$(FC) -shared -Wl,-soname,liblio-g2g.so $^ -ldl -o $@

# Empty stub libg2g.so in case an AMBER binary also has DT_NEEDED libg2g.so
libg2g.so:
	$(CC) -x c -shared -Wl,-soname,libg2g.so /dev/null -o $@

clean:
	rm -f *.o *.mod liblio-g2g.so libg2g.so
