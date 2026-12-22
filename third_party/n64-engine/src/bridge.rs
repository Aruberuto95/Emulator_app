#[cxx::bridge(namespace = "n64")]
pub mod ffi {
    struct VideoDims {
        width: u32,
        height: u32,
        needed: u32,
    }
    struct RendererMeta {
        pending_len: u32,
        frame_index: u32,
        primitive_index: u32,
    }
    unsafe extern "C++" {
        include!("n64-engine/cpp/renderer.hpp");
        type Renderer;
        // The engine must keep RDRAM allocated, unmoved and exclusive until Renderer drops.
        unsafe fn create_renderer(rdram: &mut [u8]) -> Result<UniquePtr<Renderer>>;
        fn process(self: Pin<&mut Renderer>, dmem: &[u8], registers: &mut [u32]) -> Result<u64>;
        fn set_register(self: Pin<&mut Renderer>, index: u32, value: u32);
        fn wait_pending(self: Pin<&mut Renderer>);
        fn scanout(self: Pin<&mut Renderer>, render: bool, out: &mut [u32]) -> Result<VideoDims>;
        fn copy_scanout(self: Pin<&mut Renderer>, out: &mut [u32]) -> Result<()>;
        fn capture(
            self: Pin<&mut Renderer>,
            registers: &mut [u32],
            pending: &mut [u32],
            hidden_ram: &mut [u8],
            tmem: &mut [u8],
        ) -> Result<RendererMeta>;
        fn restore(
            self: Pin<&mut Renderer>,
            registers: &[u32],
            pending: &[u32],
            hidden_ram: &[u8],
            tmem: &[u8],
            frame_index: u32,
            primitive_index: u32,
        ) -> Result<()>;
    }
}
