/* EFR32MG24B310F1536IM48 (xG24-DK2601B): 1536 KB flash, 256 KB RAM.
 * RAM_LEN is passed with --defsym so oversized configs can still be linked and
 * measured; mcu/build.py checks the result against the real 256 KB. */
MEMORY
{
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 1536K
  RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 16M
}
ENTRY(bench_nop)
SECTIONS
{
  .text : {
    KEEP(*(.bench))
    *(.text*)
    *(.rodata*)
    . = ALIGN(4);
  } > FLASH
  .ARM.exidx : { *(.ARM.exidx*) } > FLASH
  .data : { _sdata = .; *(.data*) . = ALIGN(4); _edata = .; } > RAM AT > FLASH
  .bss (NOLOAD) : { _sbss = .; *(.bss*) *(COMMON) . = ALIGN(8); _ebss = .; } > RAM
  _end_static = .;
}
