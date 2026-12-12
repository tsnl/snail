.text
.p2align 2

.globl volute_fcontext_jump
volute_fcontext_jump:
    .cfi_startproc
    sub sp, sp, #192
    stp d8, d9, [sp, #0]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    stp x23, x24, [sp, #96]
    stp x25, x26, [sp, #112]
    stp x27, x28, [sp, #128]
    stp x29, x30, [sp, #144]
    ldr x9, [x18, #0x08]
    ldr x10, [x18, #0x10]
    stp x9, x10, [sp, #160]
    ldr x9, [x18, #0x1478]
    str x9, [sp, #176]

    mov x2, sp
    mov sp, x0
    mov x0, x2

    ldp x9, x10, [sp, #160]
    str x9, [x18, #0x08]
    str x10, [x18, #0x10]
    ldr x9, [sp, #176]
    str x9, [x18, #0x1478]
    ldp d8, d9, [sp, #0]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    ldp x21, x22, [sp, #80]
    ldp x23, x24, [sp, #96]
    ldp x25, x26, [sp, #112]
    ldp x27, x28, [sp, #128]
    ldp x29, x30, [sp, #144]
    add sp, sp, #192
    ret
    .cfi_endproc

.p2align 2
.globl volute_fcontext_ontop
volute_fcontext_ontop:
    .cfi_startproc
    sub sp, sp, #192
    stp d8, d9, [sp, #0]
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    stp x19, x20, [sp, #64]
    stp x21, x22, [sp, #80]
    stp x23, x24, [sp, #96]
    stp x25, x26, [sp, #112]
    stp x27, x28, [sp, #128]
    stp x29, x30, [sp, #144]
    ldr x9, [x18, #0x08]
    ldr x10, [x18, #0x10]
    stp x9, x10, [sp, #160]
    ldr x9, [x18, #0x1478]
    str x9, [sp, #176]

    mov x3, sp
    mov sp, x0
    mov x0, x3

    ldp x9, x10, [sp, #160]
    str x9, [x18, #0x08]
    str x10, [x18, #0x10]
    ldr x9, [sp, #176]
    str x9, [x18, #0x1478]
    ldp d8, d9, [sp, #0]
    ldp d10, d11, [sp, #16]
    ldp d12, d13, [sp, #32]
    ldp d14, d15, [sp, #48]
    ldp x19, x20, [sp, #64]
    ldp x21, x22, [sp, #80]
    ldp x23, x24, [sp, #96]
    ldp x25, x26, [sp, #112]
    ldp x27, x28, [sp, #128]
    ldp x29, x30, [sp, #144]
    add sp, sp, #192
    br x2
    .cfi_endproc

.p2align 2
.globl volute_fcontext_make
volute_fcontext_make:
    .cfi_startproc
    and x0, x0, #-16
    mov x4, x0
    sub x5, x4, x1
    sub x0, x0, #192
    stp xzr, xzr, [x0, #0]
    stp xzr, xzr, [x0, #16]
    stp xzr, xzr, [x0, #32]
    stp xzr, xzr, [x0, #48]
    stp x2, xzr, [x0, #64]
    stp xzr, xzr, [x0, #80]
    stp xzr, xzr, [x0, #96]
    stp xzr, xzr, [x0, #112]
    stp xzr, xzr, [x0, #128]
    adr x3, volute_fcontext_trampoline
    stp xzr, x3, [x0, #144]
    stp x4, x5, [x0, #160]
    str x5, [x0, #176]
    ret
    .cfi_endproc

.p2align 2
volute_fcontext_trampoline:
    .cfi_startproc
    .cfi_undefined x30
    blr x19
    brk #0
    .cfi_endproc
