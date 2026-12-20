//! List output devices as cpal sees them.
use cpal::traits::{DeviceTrait, HostTrait};
fn main() {
    let host = cpal::default_host();
    if let Some(d) = host.default_output_device() {
        println!("default: {:?}", d.id().map(|i| i.to_string()));
    }
    for d in host.output_devices().unwrap() {
        println!("{:?}", d.id().map(|i| i.to_string()));
    }
}
