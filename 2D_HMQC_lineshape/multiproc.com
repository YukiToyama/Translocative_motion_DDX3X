#!/bin/csh

foreach file (./fid/*.fid)
        set basename = `basename $file .fid`
	echo "Processing $basename"
        nmrPipe -in $file \
	| nmrPipe  -fn EM -lb 5 -c 0.5                        \
	| nmrPipe  -fn ZF -zf 4                               \
	| nmrPipe  -fn FT -nodmx                              \
	| nmrPipe  -fn PS -p0 90.00 -p1 0.00 -di -verb        \
	| nmrPipe  -fn EXT -x1 3.5ppm -xn 0ppm -sw            \
	| nmrPipe  -fn TP                                     \
	| nmrPipe  -fn SP -off 0.50 -end 1.00 -pow 2 -c 0.5   \
	| nmrPipe  -fn ZF -zf 4                               \
	| nmrPipe  -fn FT -neg                                \
	| nmrPipe  -fn PS -p0 0.00 -p1 0.00 -di -verb         \
	| nmrPipe  -fn TP                                     \
	   -ov -out ./ft2/${basename}.ft2
end

