ENTRY(_start)
SECTIONS
{
  . = 0xC1900000;
  .text : { *(.text.start) *(.text.hot) *(.text .text.*) *(.rodata .rodata.*) }
  . = ALIGN(64);
  .data : { *(.data .data.*) }
  . = ALIGN(64);
  __bss_start = .;
  .bss (NOLOAD) : { *(.bss .bss.* COMMON) . = ALIGN(8); }
  __bss_end = .;
  . = ALIGN(16384);
  __page_table = .; . += 16384;
  . += 65536; __stack_top = .;
  . = ALIGN(4096); __heap = .;
  /DISCARD/ : { *(.ARM.exidx*) *(.ARM.extab*) *(.comment) *(.note*) }
}
