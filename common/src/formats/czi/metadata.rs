//! The metadata XML of a CZI (`ImageDocument`): channel names, colours
//! and wavelengths, pixel size, objective, dates, scene names, and the
//! `zeiss.*` properties.
//!
//! The properties use the names OpenSlide gives the same elements when it
//! opens a brightfield CZI, so a CZI shows the same keys whichever reader
//! opened it: the `AttachmentInfos`, `DisplaySetting`, `Information` and
//! `Scaling` elements flattened to dotted paths (`zeiss.Information.Image.
//! SizeX`), list items named after their `Id` or `Name` attribute
//! (`zeiss.Scaling.Items.X.Value`), elements that repeat under one parent
//! without such a name left out.

use roxmltree::Node;
use std::collections::{BTreeMap, HashMap};

/// Most XML nodes parsed.
const MAX_XML_NODES: u32 = 4_000_000;

/// Deepest nesting parsed: the XML parser recurses per level, and a
/// hostile document must not overflow the stack (CZI's is about a dozen
/// levels deep).
const MAX_XML_DEPTH: usize = 200;

/// Most `zeiss.*` properties kept.
const MAX_PROPERTIES: usize = 50_000;

/// Longest property value kept (characters).
const MAX_VALUE_CHARS: usize = 16 << 10;

/// What the metadata says about a channel.
#[derive(Debug, Clone, Default, PartialEq)]
pub(super) struct ChannelMeta {
    pub id: Option<String>,
    pub name: Option<String>,
    pub color: Option<[u8; 3]>,
    pub fluor: Option<String>,
    pub excitation_nm: Option<f64>,
    pub emission_nm: Option<f64>,
}

/// What eov uses of the metadata.
#[derive(Debug, Clone, Default)]
pub(super) struct Metadata {
    /// Channels in the order of their C index.
    pub channels: Vec<ChannelMeta>,
    /// Micrometres per pixel of the full-resolution plane.
    pub mpp_x: Option<f64>,
    pub mpp_y: Option<f64>,
    /// Distance between focal planes, in micrometres.
    pub z_step_um: Option<f64>,
    pub objective_power: Option<f64>,
    pub objective_name: Option<String>,
    pub scan_date: Option<String>,
    /// Bits used of each sample (`ComponentBitCount`).
    pub component_bits: Option<u32>,
    /// Scene names by scene index.
    pub scene_names: BTreeMap<i32, String>,
    pub microscope: Option<String>,
    pub comment: Option<String>,
    /// The `zeiss.*` properties.
    pub properties: BTreeMap<String, String>,
}

/// Parses the metadata XML.
pub(super) fn parse(xml: &str) -> Result<Metadata, String> {
    let depth = max_depth(xml);
    if depth > MAX_XML_DEPTH {
        return Err(format!(
            "the metadata XML is nested {depth} levels deep (at most {MAX_XML_DEPTH})"
        ));
    }
    let options = roxmltree::ParsingOptions {
        allow_dtd: false,
        nodes_limit: MAX_XML_NODES,
        ..Default::default()
    };
    let document = roxmltree::Document::parse_with_options(xml, options)
        .map_err(|error| format!("invalid metadata XML: {error}"))?;
    let root = document.root_element();
    if root.tag_name().name() != "ImageDocument" {
        return Err(format!(
            "the metadata XML's root is <{}>, not <ImageDocument>",
            root.tag_name().name()
        ));
    }
    let mut metadata = Metadata::default();
    let Some(meta) = child(root, "Metadata") else {
        return Ok(metadata);
    };
    let information = child(meta, "Information");
    let image = information.and_then(|node| child(node, "Image"));

    let listed: Vec<ChannelMeta> = image
        .and_then(|node| descend(node, &["Dimensions", "Channels"]))
        .map(|channels| children(channels, "Channel").map(channel_meta).collect())
        .unwrap_or_default();
    let displayed: Vec<ChannelMeta> = descend(meta, &["DisplaySetting", "Channels"])
        .map(|channels| children(channels, "Channel").map(channel_meta).collect())
        .unwrap_or_default();
    metadata.channels = merge_channels(listed, displayed);

    if let Some(items) = descend(meta, &["Scaling", "Items"]) {
        for distance in children(items, "Distance") {
            let metres = child_text(distance, "Value").and_then(|v| v.trim().parse::<f64>().ok());
            let micrometres = metres
                .map(|m| m * 1e6)
                .filter(|um| um.is_finite() && *um > 0.0 && *um <= 10_000.0);
            match distance.attribute("Id") {
                Some("X") => metadata.mpp_x = micrometres,
                Some("Y") => metadata.mpp_y = micrometres,
                Some("Z") => metadata.z_step_um = micrometres,
                _ => {}
            }
        }
    }

    if let Some(information) = information {
        let objective_ref = image
            .and_then(|node| descend(node, &["ObjectiveSettings", "ObjectiveRef"]))
            .and_then(|node| node.attribute("Id"));
        let objectives: Vec<Node> = descend(information, &["Instrument", "Objectives"])
            .map(|node| children(node, "Objective").collect())
            .unwrap_or_default();
        let objective = match objective_ref {
            Some(id) => objectives
                .iter()
                .find(|node| node.attribute("Id") == Some(id))
                .copied(),
            None if objectives.len() == 1 => objectives.first().copied(),
            None => None,
        };
        if let Some(objective) = objective {
            metadata.objective_power = child_text(objective, "NominalMagnification")
                .and_then(|text| text.trim().parse::<f64>().ok())
                .filter(|power| power.is_finite() && *power > 0.0 && *power <= 1000.0);
            metadata.objective_name = objective
                .attribute("Name")
                .map(str::trim)
                .filter(|name| !name.is_empty())
                .map(str::to_string);
        }
        let document = child(information, "Document");
        metadata.scan_date = document
            .and_then(|node| child_text(node, "CreationDate"))
            .or_else(|| image.and_then(|node| child_text(node, "AcquisitionDateAndTime")));
        metadata.comment = document.and_then(|node| {
            child_text(node, "Description").or_else(|| child_text(node, "Comment"))
        });
        metadata.microscope = descend(information, &["Instrument", "Microscopes", "Microscope"])
            .and_then(|node| node.attribute("Name"))
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_string);
    }
    if let Some(image) = image {
        metadata.component_bits = child_text(image, "ComponentBitCount")
            .and_then(|text| text.trim().parse::<u32>().ok())
            .filter(|bits| (1..=64).contains(bits));
        if let Some(scenes) = descend(image, &["Dimensions", "S", "Scenes"]) {
            for scene in children(scenes, "Scene") {
                if let (Some(index), Some(name)) = (
                    scene
                        .attribute("Index")
                        .and_then(|i| i.trim().parse::<i32>().ok()),
                    scene
                        .attribute("Name")
                        .map(str::trim)
                        .filter(|n| !n.is_empty()),
                ) {
                    metadata.scene_names.insert(index, name.to_string());
                }
            }
        }
    }

    let mut path = vec!["zeiss".to_string()];
    for name in [
        "AttachmentInfos",
        "DisplaySetting",
        "Information",
        "Scaling",
    ] {
        if let Some(node) = child(meta, name) {
            flatten(node, name.to_string(), &mut path, &mut metadata.properties);
        }
    }
    Ok(metadata)
}

/// How deeply the elements of `xml` nest, from its tags alone (comments,
/// CDATA sections and processing instructions skipped).
fn max_depth(xml: &str) -> usize {
    let mut depth = 0usize;
    let mut deepest = 0usize;
    let mut rest = xml;
    while let Some(at) = rest.find('<') {
        rest = &rest[at..];
        let skip = if let Some(tail) = rest.strip_prefix("<!--") {
            tail.find("-->").map(|end| 4 + end + 3)
        } else if let Some(tail) = rest.strip_prefix("<![CDATA[") {
            tail.find("]]>").map(|end| 9 + end + 3)
        } else if let Some(tail) = rest.strip_prefix("<?") {
            tail.find("?>").map(|end| 2 + end + 2)
        } else if rest.starts_with("</") {
            depth = depth.saturating_sub(1);
            rest.find('>').map(|end| end + 1)
        } else {
            // An opening tag; its `>` may appear inside attribute values.
            let mut quote: Option<char> = None;
            let end = rest.char_indices().skip(1).find_map(|(i, c)| {
                match (quote, c) {
                    (None, '"' | '\'') => quote = Some(c),
                    (Some(q), _) if q == c => quote = None,
                    (None, '>') => return Some(i),
                    _ => {}
                }
                None
            });
            if let Some(end) = end {
                depth += 1;
                deepest = deepest.max(depth);
                if rest[..end].ends_with('/') {
                    depth -= 1;
                }
            }
            end.map(|end| end + 1)
        };
        let Some(skip) = skip else { break };
        rest = &rest[skip..];
    }
    deepest
}

/// The first child element called `name`.
fn child<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Option<Node<'a, 'input>> {
    node.children()
        .find(|child| child.is_element() && child.tag_name().name() == name)
}

/// The child elements called `name`.
fn children<'a, 'input: 'a>(
    node: Node<'a, 'input>,
    name: &'a str,
) -> impl Iterator<Item = Node<'a, 'input>> + 'a {
    node.children()
        .filter(move |child| child.is_element() && child.tag_name().name() == name)
}

/// The element reached through `path` of child names.
fn descend<'a, 'input>(node: Node<'a, 'input>, path: &[&str]) -> Option<Node<'a, 'input>> {
    path.iter().try_fold(node, |node, name| child(node, name))
}

/// The trimmed text of the child element `name`, if not empty.
fn child_text(node: Node, name: &str) -> Option<String> {
    child(node, name)
        .and_then(|child| child.text())
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

/// A wavelength in nanometres, if plausible.
fn wavelength(text: Option<String>) -> Option<f64> {
    text.and_then(|text| text.trim().parse::<f64>().ok())
        .filter(|nm| nm.is_finite() && (100.0..=2000.0).contains(nm))
}

/// A CZI colour: `#AARRGGBB` or `#RRGGBB`.
pub(super) fn parse_color(text: &str) -> Option<[u8; 3]> {
    let hex = text.trim().trim_start_matches('#');
    if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let rgb = match hex.len() {
        8 => &hex[2..],
        6 => hex,
        _ => return None,
    };
    let byte = |at: usize| u8::from_str_radix(&rgb[at..at + 2], 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// A `Channel` element of `Information/Image/Dimensions/Channels` or of
/// `DisplaySetting/Channels`.
fn channel_meta(node: Node) -> ChannelMeta {
    let attribute = |name: &str| {
        node.attribute(name)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_string)
    };
    ChannelMeta {
        id: attribute("Id"),
        name: attribute("Name")
            .or_else(|| child_text(node, "ShortName"))
            .or_else(|| child_text(node, "DyeName")),
        color: child_text(node, "Color").and_then(|text| parse_color(&text)),
        fluor: child_text(node, "Fluor").or_else(|| child_text(node, "DyeName")),
        excitation_nm: wavelength(child_text(node, "ExcitationWavelength"))
            .or_else(|| wavelength(child_text(node, "DyeMaxExcitation"))),
        emission_nm: wavelength(child_text(node, "EmissionWavelength"))
            .or_else(|| wavelength(child_text(node, "DyeMaxEmission"))),
    }
}

/// The channels of `Information` completed from the display settings
/// (matched by `Id`, else by position).
fn merge_channels(listed: Vec<ChannelMeta>, displayed: Vec<ChannelMeta>) -> Vec<ChannelMeta> {
    let count = listed.len().max(displayed.len());
    (0..count)
        .map(|index| {
            let mut channel = listed.get(index).cloned().unwrap_or_default();
            let shown = channel
                .id
                .as_ref()
                .and_then(|id| displayed.iter().find(|d| d.id.as_ref() == Some(id)))
                .or_else(|| displayed.get(index));
            if let Some(shown) = shown {
                channel.id = channel.id.or_else(|| shown.id.clone());
                channel.name = channel.name.or_else(|| shown.name.clone());
                channel.color = channel.color.or(shown.color);
                channel.fluor = channel.fluor.or_else(|| shown.fluor.clone());
                channel.excitation_nm = channel.excitation_nm.or(shown.excitation_nm);
                channel.emission_nm = channel.emission_nm.or(shown.emission_nm);
            }
            channel
        })
        .collect()
}

/// The property name of `node` under a parent called `parent`: list items
/// (`Scenes/Scene`, `Items/Distance`) are named after their `Id` or `Name`
/// attribute, and left out without one.
fn property_name(node: Node, parent: &str) -> Option<String> {
    let name = node.tag_name().name();
    let is_item =
        parent.strip_suffix('s') == Some(name) || (parent == "Items" && name == "Distance");
    if is_item {
        node.attribute("Id")
            .or_else(|| node.attribute("Name"))
            .map(str::to_string)
    } else {
        Some(name.to_string())
    }
}

/// Adds the properties of `node`, called `name`, under `path`.
fn flatten(node: Node, name: String, path: &mut Vec<String>, out: &mut BTreeMap<String, String>) {
    if out.len() >= MAX_PROPERTIES {
        return;
    }
    path.push(name);
    let add = |key: String, value: &str, out: &mut BTreeMap<String, String>| {
        if value.trim().is_empty() || out.len() >= MAX_PROPERTIES {
            return;
        }
        let value = if value.chars().count() > MAX_VALUE_CHARS {
            let mut cut: String = value.chars().take(MAX_VALUE_CHARS).collect();
            cut.push('…');
            cut
        } else {
            value.to_string()
        };
        out.insert(key, value);
    };
    for attribute in node.attributes() {
        add(
            format!("{}.{}", path.join("."), attribute.name()),
            attribute.value(),
            out,
        );
    }
    // List items are recognised by the name their parent has in the path.
    let parent = path.last().cloned().unwrap_or_default();
    let named: Vec<(Node, Option<String>)> = node
        .children()
        .filter(Node::is_element)
        .map(|child| (child, property_name(child, &parent)))
        .collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for name in named.iter().filter_map(|(_, name)| name.as_deref()) {
        *counts.entry(name).or_default() += 1;
    }
    for text in node.children().filter(Node::is_text) {
        if let Some(text) = text.text() {
            add(path.join("."), text, out);
        }
    }
    for (child, name) in &named {
        if let Some(name) = name
            && counts.get(name.as_str()) == Some(&1)
        {
            flatten(*child, name.clone(), path, out);
        }
    }
    path.pop();
}

#[cfg(test)]
mod tests {
    use super::*;

    const XML: &str = r##"<ImageDocument><Metadata>
      <Information>
        <Document><CreationDate>2023-12-04T17:40:00-05:00</CreationDate></Document>
        <Image>
          <ComponentBitCount>14</ComponentBitCount>
          <SizeX>100</SizeX>
          <Dimensions>
            <Channels>
              <Channel Id="Channel:0" Name="DAPI">
                <ExcitationWavelength>353</ExcitationWavelength>
                <EmissionWavelength>465</EmissionWavelength>
                <Color>#FF0000FF</Color>
                <Fluor>DAPI</Fluor>
              </Channel>
              <Channel Id="Channel:1" Name="EGFP">
                <EmissionWavelength>nonsense</EmissionWavelength>
              </Channel>
            </Channels>
            <S><Scenes>
              <Scene Index="0" Name="ScanRegion0"/>
              <Scene Index="1" Name="ScanRegion1"/>
            </Scenes></S>
          </Dimensions>
          <ObjectiveSettings><ObjectiveRef Id="Objective:1"/></ObjectiveSettings>
        </Image>
        <Instrument>
          <Microscopes><Microscope Id="Microscope:1" Name="Axioscan 7"/></Microscopes>
          <Objectives>
            <Objective Id="Objective:0" Name="Other"><NominalMagnification>5</NominalMagnification></Objective>
            <Objective Id="Objective:1" Name="Plan-Apochromat 20x/0.8 M27">
              <NominalMagnification>20</NominalMagnification>
            </Objective>
          </Objectives>
        </Instrument>
      </Information>
      <Scaling><Items>
        <Distance Id="X"><Value>2.2E-07</Value></Distance>
        <Distance Id="Y"><Value>2.3E-07</Value></Distance>
        <Distance Id="Z"><Value>1E-06</Value></Distance>
      </Items></Scaling>
      <DisplaySetting><Channels>
        <Channel Id="Channel:1" Name="EGFP"><Color>#FF00FF5B</Color><DyeMaxEmission>509</DyeMaxEmission></Channel>
        <Channel Id="Channel:0" Name="DAPI"><Color>#FFFFFFFF</Color></Channel>
      </Channels></DisplaySetting>
    </Metadata></ImageDocument>"##;

    #[test]
    fn channels_scaling_objective_and_dates_are_read() {
        let metadata = parse(XML).unwrap();
        assert_eq!(metadata.channels.len(), 2);
        let dapi = &metadata.channels[0];
        assert_eq!(dapi.name.as_deref(), Some("DAPI"));
        assert_eq!(dapi.color, Some([0, 0, 255]), "the Information colour wins");
        assert_eq!(dapi.excitation_nm, Some(353.0));
        assert_eq!(dapi.emission_nm, Some(465.0));
        assert_eq!(dapi.fluor.as_deref(), Some("DAPI"));
        let egfp = &metadata.channels[1];
        assert_eq!(egfp.color, Some([0, 255, 0x5B]), "matched by Id");
        assert_eq!(egfp.emission_nm, Some(509.0));
        assert!((metadata.mpp_x.unwrap() - 0.22).abs() < 1e-12);
        assert!((metadata.mpp_y.unwrap() - 0.23).abs() < 1e-12);
        assert!((metadata.z_step_um.unwrap() - 1.0).abs() < 1e-12);
        assert_eq!(metadata.objective_power, Some(20.0));
        assert_eq!(
            metadata.objective_name.as_deref(),
            Some("Plan-Apochromat 20x/0.8 M27")
        );
        assert_eq!(
            metadata.scan_date.as_deref(),
            Some("2023-12-04T17:40:00-05:00")
        );
        assert_eq!(metadata.component_bits, Some(14));
        assert_eq!(metadata.scene_names[&1], "ScanRegion1");
        assert_eq!(metadata.microscope.as_deref(), Some("Axioscan 7"));
    }

    #[test]
    fn properties_use_openslide_names() {
        let metadata = parse(XML).unwrap();
        let p = &metadata.properties;
        assert_eq!(p["zeiss.Information.Image.SizeX"], "100");
        assert_eq!(p["zeiss.Scaling.Items.X.Value"], "2.2E-07");
        assert_eq!(
            p["zeiss.Information.Image.Dimensions.Channels.Channel:0.Fluor"],
            "DAPI"
        );
        assert_eq!(
            p["zeiss.Information.Image.Dimensions.Channels.Channel:1.Name"],
            "EGFP"
        );
        assert_eq!(
            p["zeiss.Information.Instrument.Objectives.Objective:1.NominalMagnification"],
            "20"
        );
        assert_eq!(
            p["zeiss.Information.Image.Dimensions.S.Scenes.ScanRegion0.Index"],
            "0"
        );
        assert_eq!(
            p["zeiss.Information.Image.ObjectiveSettings.ObjectiveRef.Id"],
            "Objective:1"
        );
        assert!(p.keys().all(|key| key.starts_with("zeiss.")));
    }

    #[test]
    fn deep_documents_are_refused() {
        // A hundred thousand nested elements would overflow the stack of
        // the XML parser.
        let deep = format!(
            "<ImageDocument>{}{}</ImageDocument>",
            "<a>".repeat(100_000),
            "</a>".repeat(100_000)
        );
        let error = parse(&deep).unwrap_err();
        assert!(error.contains("nested"), "{error}");
        assert_eq!(max_depth("<a><b/><c x='>'><d/></c></a>"), 3);
        assert_eq!(
            max_depth("<a><!-- <b><c> --><![CDATA[<x>]]><?p <y>?></a>"),
            1
        );
        // Deeper than is ever used, but fine.
        let nested = format!(
            "<ImageDocument><Metadata>{}<Information/>{}</Metadata></ImageDocument>",
            "<a>".repeat(100),
            "</a>".repeat(100)
        );
        assert!(parse(&nested).is_ok());
    }

    #[test]
    fn colours_and_bad_documents() {
        assert_eq!(parse_color("#FF00FF5B"), Some([0, 255, 0x5B]));
        assert_eq!(parse_color("#123456"), Some([0x12, 0x34, 0x56]));
        assert_eq!(parse_color("#12345"), None);
        assert_eq!(parse_color("#GG0000FF"), None);
        assert!(parse("<OME/>").is_err());
        assert!(parse("not xml").is_err());
        let empty = parse("<ImageDocument/>").unwrap();
        assert!(empty.channels.is_empty() && empty.properties.is_empty());
        // A DTD (entity expansion) is refused.
        assert!(parse("<!DOCTYPE x [<!ENTITY a 'b'>]><ImageDocument/>").is_err());
    }
}
