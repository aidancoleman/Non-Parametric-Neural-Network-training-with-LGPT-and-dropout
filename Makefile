CC = mpicc
CFLAGS = -O3 -fopenmp -Wall -I.  
LDFLAGS = -lm

TRAIN_OBJS = nn.o forward.o rng.o util.o data.o lg_pt.o io.o main_train.o
INFER_OBJS = nn.o forward.o rng.o util.o io.o main_infer.o

.PHONY: all clean

all: train infer

###############################
# Training executable (MPI+OpenMP)
train: $(TRAIN_OBJS)
	$(CC) $(CFLAGS) -o train $(TRAIN_OBJS) $(LDFLAGS)

# Inference executable (OpenMP only)
infer: $(INFER_OBJS)
	gcc $(CFLAGS) -o infer $(INFER_OBJS) $(LDFLAGS)

###############################
# Compile individual .o files
nn.o: nn.c nn.h
	gcc $(CFLAGS) -c nn.c

forward.o: forward.c nn.h
	gcc $(CFLAGS) -c forward.c

rng.o: rng.c rng.h
	gcc $(CFLAGS) -c rng.c

util.o: util.c util.h nn.h
	gcc $(CFLAGS) -c util.c

io.o: io.c nn.h
	gcc $(CFLAGS) -c io.c
	
data.o: data.c data.h
	gcc $(CFLAGS) -c data.c

lg_pt.o: lg_pt.c lg_pt.h nn.h rng.h util.h
	$(CC) $(CFLAGS) -c lg_pt.c

main_train.o: main_train.c nn.h forward.h rng.h util.h data.h lg_pt.h
	$(CC) $(CFLAGS) -c main_train.c

main_infer.o: main_infer.c nn.h forward.h rng.h util.h
	gcc $(CFLAGS) -c main_infer.c

###############################
# Clean up
clean:
	rm -f *.o train infer
